"""Bucle de entrenamiento de Zenith: AdamW, calentamiento y coseno, acumulación, precisión mixta,
detección de NaN/Inf, puntos de control reanudables y exportación GGUF.

    python -m zenith_lm.entrenamiento --config configs/diminuto-cpu.json [--reanudar] [--hasta N]
        [--exportar-gguf SALIDA.gguf]
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import signal
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import afinacion, punto_control
from .configuracion import PRESETS, ConfigZenith
from .lotes import IGNORAR, ConjuntoTokens, MezclaTokens, huella_archivo
from .modelo import ZenithModelo

PRECISIONES = ("fp32", "bf16", "fp16")


class ErrorNumerico(RuntimeError):
    """Demasiados pasos seguidos con pérdida o gradiente no finitos."""


@dataclass(frozen=True)
class ConfigEntrenamiento:
    modelo: str | dict
    datos: str | list[dict]
    salida: str
    datos_validacion: str | None = None
    tokenizador: str | None = None
    contexto: int | None = None
    semilla: int = 0
    micro_lote: int = 2
    acumulacion: int = 1
    pasos: int = 100
    lr: float = 3e-4
    lr_minimo_ratio: float = 0.1
    calentamiento: int = 10
    beta1: float = 0.9
    beta2: float = 0.95
    epsilon_adam: float = 1e-8
    weight_decay: float = 0.1
    recorte: float = 1.0
    precision: str = "fp32"
    recomputar: bool = False
    dispositivo: str = "cpu"
    cada_punto_control: int = 50
    cada_registro: int = 1
    cada_evaluacion: int = 0
    nan_max_consecutivos: int = 3
    trozo_perdida: int = 1024
    hilos: int | None = None
    determinista: bool = False
    # 0 conserva todos los puntos; N > 0 deja solo los N más recientes tras cada guardado.
    conservar_puntos: int = 0
    lote_global: int | None = None
    cada_minutos: float | None = None
    espejo: str | None = None
    sft: bool = False

    def __post_init__(self):
        if type(self.sft) is not bool or (self.sft and not self.tokenizador):
            raise ValueError("Un SFT exige sft=true y la ruta al tokenizador original")
        if self.precision not in PRECISIONES:
            raise ValueError(f"Precisión desconocida: {self.precision}")
        if self.dispositivo not in ("cpu", "cuda", "auto"):
            raise ValueError(f"Dispositivo desconocido: {self.dispositivo}")
        if self.precision == "fp16" and self.dispositivo == "cpu":
            raise ValueError("fp16 necesita GradScaler y solo se admite en CUDA")
        if min(self.micro_lote, self.acumulacion, self.pasos, self.trozo_perdida, self.nan_max_consecutivos,
               self.cada_punto_control, self.cada_registro) < 1 or self.calentamiento < 0:
            raise ValueError("Tamaños de lote, pasos y límites deben ser positivos")
        if self.lote_global is not None:
            if self.lote_global < self.micro_lote or self.lote_global % self.micro_lote:
                raise ValueError("El lote global debe ser un múltiplo positivo del microlote")
            object.__setattr__(self, "acumulacion", self.lote_global // self.micro_lote)
        if self.cada_minutos is not None and (not math.isfinite(self.cada_minutos) or self.cada_minutos <= 0):
            raise ValueError("El intervalo de guardado debe ser finito y positivo")
        if self.conservar_puntos < 0:
            raise ValueError("conservar_puntos no puede ser negativo")
        if not (0 <= self.lr_minimo_ratio <= 1 and self.lr > 0 and self.recorte > 0):
            raise ValueError("Tasa de aprendizaje o recorte fuera de rango")
        if isinstance(self.modelo, str) and self.modelo not in PRESETS:
            raise ValueError(f"Preset desconocido: {self.modelo}")

    @property
    def muestras_por_paso(self) -> int:
        return self.micro_lote * self.acumulacion

    def config_modelo(self) -> ConfigZenith:
        return PRESETS[self.modelo] if isinstance(self.modelo, str) else ConfigZenith(**self.modelo)

    @classmethod
    def desde_json(cls, ruta: Path) -> "ConfigEntrenamiento":
        return cls(**json.loads(ruta.read_text(encoding="utf-8")))


@dataclass
class Estado:
    paso: int = 0
    muestras: int = 0
    tokens: int = 0
    saltados: int = 0
    consecutivos: int = 0
    consumidos_por_fuente: dict[str, int] = field(default_factory=dict)
    consumidos_por_idioma: dict[str, int] = field(default_factory=dict)


def clasificar_salto(perdida_finita: bool, norma_finita: bool, escala_previa: float | None) -> str | None:
    """Motivo por el que un paso con objetivos no actualiza los pesos, o None si es válido.

    Con GradScaler, un gradiente infinito mientras la escala aún puede bajar es el mecanismo normal
    del escalador (la escala inicial 65536 suele desbordar los primeros pasos): se salta el paso sin
    contarlo como fallo. Con la escala ya en 1 o menos, reducirla no arregla nada y es un fallo real,
    igual que una pérdida no finita, que el escalador no puede causar porque no la toca.
    """
    if not perdida_finita:
        return "no_finito"
    if norma_finita:
        return None
    return "desbordamiento_fp16" if escala_previa is not None and escala_previa > 1.0 else "no_finito"


def huella_pesos(modelo: ZenithModelo) -> str:
    resumen = hashlib.sha256()
    for nombre, matriz in modelo.pesos_numpy().items():
        resumen.update(nombre.encode())
        resumen.update(matriz.astype("<f4").tobytes())
    return resumen.hexdigest()


def _commit() -> str | None:
    try:
        salida = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                                cwd=Path(__file__).resolve().parent)
    except (OSError, subprocess.CalledProcessError):
        return None
    return salida.stdout.strip()


def _memoria_proceso_mib() -> dict[str, int]:
    medidas = {}
    for linea in Path("/proc/self/status").read_text().splitlines():
        clave, _, resto = linea.partition(":")
        if clave in ("VmRSS", "VmHWM"):
            medidas[clave] = int(resto.split()[0]) // 1024
    return {"ram_mib": medidas["VmRSS"], "ram_pico_mib": medidas["VmHWM"]}


class Entrenador:
    def __init__(self, cfg: ConfigEntrenamiento, *, salida_nueva: bool = False):
        self.cfg = cfg
        self.estado = Estado()
        if cfg.hilos:
            torch.set_num_threads(cfg.hilos)
        if cfg.determinista:
            # cuBLAS solo es determinista con esta variable, y se lee al crear su contexto: tiene que
            # fijarse antes de la primera operación CUDA. Con `warn_only=True` su ausencia no fallaría,
            # solo dejaría el resultado dependiente del orden de los hilos.
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
        self.dispositivo = torch.device("cuda" if cfg.dispositivo == "auto" and torch.cuda.is_available()
                                        else "cpu" if cfg.dispositivo == "auto" else cfg.dispositivo)
        if self.dispositivo.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Se pidió CUDA y no está disponible")
        if cfg.precision == "bf16" and self.dispositivo.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Esta GPU no soporta BF16; usa fp16")
        self.config_modelo = cfg.config_modelo()
        self.linaje_sft: dict | None = None
        self.sha_tokenizador_sft: str | None = None
        if cfg.sft:
            from .tokenizador import cargar
            ruta = Path(cfg.tokenizador)
            tok = cargar(ruta)
            if tok.get_vocab_size() != self.config_modelo.vocabulario:
                raise ValueError("El tokenizador SFT no tiene el vocabulario del modelo")
            self.sha_tokenizador_sft = huella_archivo(ruta)
            datos = [f["ruta"] for f in cfg.datos] if isinstance(cfg.datos, list) else [cfg.datos]
            for carpeta in datos + ([cfg.datos_validacion] if cfg.datos_validacion else []):
                afinacion.validar_corpus_sft(Path(carpeta), self.sha_tokenizador_sft)
        contexto = cfg.contexto or self.config_modelo.contexto
        if contexto > self.config_modelo.contexto:
            raise ValueError("El contexto de entrenamiento supera el del modelo")
        self.conjunto = (MezclaTokens(cfg.datos, contexto, cfg.semilla) if isinstance(cfg.datos, list)
                         else ConjuntoTokens(Path(cfg.datos), contexto, cfg.semilla))
        if self.conjunto.vocabulario != self.config_modelo.vocabulario:
            raise ValueError("El vocabulario de los datos no coincide con el del modelo")
        self.validacion = (ConjuntoTokens(Path(cfg.datos_validacion), contexto, cfg.semilla)
                           if cfg.datos_validacion else None)

        self.modelo = ZenithModelo(self.config_modelo, dispositivo=self.dispositivo, recomputar=cfg.recomputar)
        self.modelo.reiniciar(cfg.semilla)
        pesos = self.modelo.pesos()
        # Normas y embedding (atado a la salida) sin decaimiento; el resto de matrices con él.
        con = [p for n, p in pesos.items() if p.ndim >= 2 and n != "token_embd.weight"]
        sin = [p for n, p in pesos.items() if p.ndim < 2 or n == "token_embd.weight"]
        self.optimizador = torch.optim.AdamW(
            [{"params": con, "weight_decay": cfg.weight_decay}, {"params": sin, "weight_decay": 0.0}],
            lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), eps=cfg.epsilon_adam,
            fused=self.dispositivo.type == "cuda")
        self.escalador = torch.amp.GradScaler("cuda") if cfg.precision == "fp16" else None
        self.salida = Path(cfg.salida)
        self.salida.mkdir(mode=0o700 if cfg.sft else 0o777, parents=True, exist_ok=not salida_nueva)
        if salida_nueva and cfg.espejo:
            Path(cfg.espejo).mkdir(mode=0o700, parents=True, exist_ok=False)
        self._guardado_en = -1

    def iniciar_sft(self, ruta: Path, sha_original: str) -> None:
        """Copia sólo los pesos de un punto verificado; conserva Opt/RNG de la nueva ejecución."""
        if (not self.cfg.sft or self.linaje_sft is not None or self.estado != Estado()
                or self.optimizador.state):
            raise ValueError("Sólo se puede inicializar un SFT nuevo, antes de su primer paso")
        if afinacion.validar_sha256(sha_original) != self.sha_tokenizador_sft:
            raise ValueError("El tokenizador SFT no coincide con la huella original declarada")
        ruta = ruta.resolve(strict=True)
        for destino in (self.salida, Path(self.cfg.espejo) if self.cfg.espejo else None):
            if destino is not None and ruta.is_relative_to(destino.resolve()):
                raise ValueError("El punto base no puede vivir dentro de la salida o espejo del SFT")
        punto = punto_control.cargar(ruta)
        sha_registrado = punto.get("tokenizador_sha256")
        if sha_registrado is not None and sha_registrado != sha_original:
            raise ValueError("La huella declarada no reproduce el tokenizador registrado por el punto base")
        pesos = afinacion.pesos_de_base(
            punto, self.config_modelo,
            lambda p: (isinstance(p, torch.Tensor) and p.dtype == torch.float32 and p.layout == torch.strided
                       and p.device.type == "cpu" and bool(torch.isfinite(p).all())))
        sha_punto = afinacion.validar_sha256(ruta.with_name(ruta.name + ".sha256").read_text(
            encoding="ascii").strip())
        # Descartar estado de AdamW, RNG, posiciones y escalador de preentrenamiento.
        del punto
        with torch.no_grad():
            for nombre, destino in self.modelo.pesos().items():
                destino.copy_(pesos[nombre])
        torch.manual_seed(self.cfg.semilla)
        self.linaje_sft = {"punto_base_sha256": sha_punto, "tokenizador_sha256": sha_original}
        self._registrar({"evento": "iniciar_sft", "paso": 0, "linaje_sft": self.linaje_sft})

    def lr(self, paso: int) -> float:
        """Calentamiento lineal y coseno hasta `lr·lr_minimo_ratio`. Solo depende del paso, así que
        reanudar no necesita estado de planificador."""
        cfg = self.cfg
        if paso < cfg.calentamiento:
            return cfg.lr * (paso + 1) / cfg.calentamiento
        avance = (paso - cfg.calentamiento) / max(1, cfg.pasos - cfg.calentamiento)
        coseno = 0.5 * (1 + math.cos(math.pi * min(1.0, avance)))
        return cfg.lr * (cfg.lr_minimo_ratio + (1 - cfg.lr_minimo_ratio) * coseno)

    def _autocast(self):
        if self.cfg.precision == "fp32":
            return contextlib.nullcontext()
        dtype = torch.bfloat16 if self.cfg.precision == "bf16" else torch.float16
        return torch.autocast(device_type=self.dispositivo.type, dtype=dtype)

    def paso(self) -> dict:
        """Un paso de optimización sobre el lote global (micro_lote × acumulacion muestras).

        La pérdida de cada microlote se divide por los objetivos válidos de TODO el lote global, de
        modo que acumular da el mismo gradiente que procesar el lote de una vez.
        """
        if self.cfg.sft and self.linaje_sft is None:
            raise ValueError("Inicializa o reanuda el SFT antes de entrenar")
        cfg, estado = self.cfg, self.estado
        global_ = cfg.muestras_por_paso
        x, y, procedencias = self.conjunto.lote_con_procedencia(estado.muestras, global_)
        validos_por_muestra = np.count_nonzero(y != IGNORAR, axis=1)
        validos = int(validos_por_muestra.sum())
        procesados = y.size
        x, y = torch.from_numpy(x).to(self.dispositivo), torch.from_numpy(y).to(self.dispositivo)
        lr = self.lr(estado.paso)
        for grupo in self.optimizador.param_groups:
            grupo["lr"] = lr
        if self.dispositivo.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        inicio = time.perf_counter()

        perdida = torch.zeros((), dtype=torch.float32, device=self.dispositivo)
        norma = torch.zeros((), dtype=torch.float32, device=self.dispositivo)
        # Un lote sin objetivos (todo enmascarado) no es un fallo numérico.
        motivo = "sin_objetivos" if validos == 0 else None
        escala_previa = self.escalador.get_scale() if self.escalador else None
        if validos > 0:
            self.modelo.train()
            self.optimizador.zero_grad(set_to_none=True)
            for xm, ym in zip(x.split(cfg.micro_lote), y.split(cfg.micro_lote), strict=True):
                with self._autocast():
                    suma, _ = self.modelo.suma_perdida(xm, ym, cfg.trozo_perdida)
                media = suma / validos
                (self.escalador.scale(media) if self.escalador else media).backward()
                perdida += media.detach()
            if self.escalador:
                self.escalador.unscale_(self.optimizador)
            norma = torch.nn.utils.clip_grad_norm_(self.modelo.parameters(), cfg.recorte)
            motivo = clasificar_salto(bool(torch.isfinite(perdida)), bool(torch.isfinite(norma)), escala_previa)
            if motivo is None:
                if self.escalador:
                    self.escalador.step(self.optimizador)
                else:
                    self.optimizador.step()
            if self.escalador:
                self.escalador.update()
            # Los gradientes de un paso saltado pueden ser NaN: no deben sobrevivir al siguiente.
            self.optimizador.zero_grad(set_to_none=True)
        if self.dispositivo.type == "cuda":
            torch.cuda.synchronize()
        segundos = time.perf_counter() - inicio

        saltado = motivo is not None
        estado.paso += 1
        # La posición avanza también en un paso saltado: repetir el mismo lote lo saltaría para siempre.
        estado.muestras += global_
        if saltado:
            estado.saltados += 1
            # Solo los no finitos reales acercan al aborto; un desbordamiento del escalador deja la
            # racha como estaba y un lote sin objetivos la corta.
            if motivo == "no_finito":
                estado.consecutivos += 1
            elif motivo == "sin_objetivos":
                estado.consecutivos = 0
        else:
            estado.tokens += validos
            estado.consecutivos = 0
            for (fuente, idioma), cantidad in zip(procedencias, validos_por_muestra, strict=True):
                if cantidad:
                    for contador, clave in ((estado.consumidos_por_fuente, fuente),
                                            (estado.consumidos_por_idioma, idioma)):
                        contador[clave] = contador.get(clave, 0) + int(cantidad)
        registro = {
            "paso": estado.paso, "perdida": float(perdida) if not saltado else None,
            "perplexity": math.exp(min(float(perdida), 50)) if not saltado else None,
            "lr": lr, "norma_gradiente": float(norma) if math.isfinite(float(norma)) else None,
            "tokens_validos": validos, "tokens_procesados": procesados,
            "tokens_procesados_s": procesados / segundos if segundos > 0 else None,
            "tokens_s": validos / segundos if segundos > 0 else None, "segundos_paso": segundos,
            "saltado": saltado, "motivo_salto": motivo, "saltados_total": estado.saltados,
            "muestras": estado.muestras, "dispositivo": str(self.dispositivo),
            "micro_lote": cfg.micro_lote, "lote_global": cfg.muestras_por_paso, "precision": cfg.precision,
            "consumidos_por_fuente": dict(estado.consumidos_por_fuente),
            "consumidos_por_idioma": dict(estado.consumidos_por_idioma),
            "escala_fp16": self.escalador.get_scale() if self.escalador else None,
            **_memoria_proceso_mib(),
        }
        if self.dispositivo.type == "cuda":
            registro["vram_pico_mib"] = torch.cuda.max_memory_allocated() // 2 ** 20
            registro["vram_reservada_pico_mib"] = torch.cuda.max_memory_reserved() // 2 ** 20
        if estado.consecutivos >= cfg.nan_max_consecutivos:
            self._registrar({**registro, "evento": "abortado_numerico"})
            raise ErrorNumerico(f"{estado.consecutivos} pasos seguidos con valores no finitos "
                                f"(último: paso {estado.paso})")
        return registro

    @torch.no_grad()
    def evaluar(self, conjunto: ConjuntoTokens, max_por_idioma: int = 8) -> dict[str, dict]:
        """Pérdida por idioma declarado en el índice, en nats por token. No es bits por byte."""
        self.modelo.eval()
        resultado = {}
        for idioma, indices in sorted(conjunto.indices_por_idioma().items()):
            suma, n = 0.0, 0
            for indice in indices[:max_por_idioma]:
                x, y = conjunto.ventana(indice)
                with self._autocast():
                    s, validos = self.modelo.suma_perdida(
                        torch.from_numpy(x[None]).to(self.dispositivo),
                        torch.from_numpy(y[None]).to(self.dispositivo), self.cfg.trozo_perdida)
                suma, n = suma + float(s), n + int(validos)
            resultado[idioma] = {"perdida": suma / n if n else None, "tokens": n,
                                 "perplexity": math.exp(min(suma / n, 50)) if n else None}
        return resultado

    def _registrar(self, registro: dict) -> None:
        with (self.salida / "metricas.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    def entrenar(self, hasta: int | None = None, *, detener=None) -> None:
        cfg = self.cfg
        objetivo = cfg.pasos if hasta is None else hasta
        proximo = time.monotonic() + cfg.cada_minutos * 60 if cfg.cada_minutos else math.inf
        fin_sesion = self.salida / "FIN_SESION"
        while self.estado.paso < objetivo:
            if fin_sesion.exists():
                # Se consume: si sobreviviera, el siguiente `--reanudar` (PC → Colab → PC) saldría sin dar un paso.
                fin_sesion.unlink(missing_ok=True)
                break
            if detener is not None and detener():
                break
            registro = self.paso()
            if self.estado.paso % cfg.cada_registro == 0:
                self._registrar(registro)
            if cfg.cada_evaluacion and self.validacion and self.estado.paso % cfg.cada_evaluacion == 0:
                self._registrar({"paso": self.estado.paso, "evaluacion": self.evaluar(self.validacion)})
            if self.estado.paso % cfg.cada_punto_control == 0 or time.monotonic() >= proximo:
                self.guardar()
                proximo = time.monotonic() + cfg.cada_minutos * 60 if cfg.cada_minutos else math.inf
        if self._guardado_en != self.estado.paso:
            self.guardar()

    def guardar(self) -> Path:
        if self.cfg.sft and self.linaje_sft is None:
            raise ValueError("No se puede guardar un SFT sin un punto de partida")
        ruta = self.salida / punto_control.nombre(self.estado.paso)
        punto_control.guardar(ruta, {
            "pesos": {n: p.detach().cpu() for n, p in self.modelo.pesos().items()},
            "optimizador": self.optimizador.state_dict(),
            "escalador": self.escalador.state_dict() if self.escalador else None,
            "estado": asdict(self.estado),
            "rng": {"cpu": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if self.dispositivo.type == "cuda" else None},
            "configuracion": json.dumps({**asdict(self.cfg), "lote_global": self.cfg.muestras_por_paso}, sort_keys=True),
            "huella_datos": self.conjunto.huella,
            "huella_muestras": self.conjunto.huella_muestras(),
            "huella_pesos": huella_pesos(self.modelo),
            # Solo informativo: reanudar en otro dispositivo es legítimo, pero no es idéntico bit a bit.
            "dispositivo": self.dispositivo.type,
            "versiones": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
            "commit": _commit(),
            **({"linaje_sft": self.linaje_sft, "tokenizador_sha256": self.sha_tokenizador_sft}
               if self.linaje_sft else {}),
        }, espejo=Path(self.cfg.espejo) if self.cfg.espejo else None)
        self._guardado_en = self.estado.paso
        if self.cfg.conservar_puntos:
            punto_control.rotar(self.salida, self.cfg.conservar_puntos)
            # El espejo es Drive, donde la cuota se agota antes que en el disco local.
            if self.cfg.espejo:
                punto_control.rotar(Path(self.cfg.espejo), self.cfg.conservar_puntos)
        return ruta

    def restaurar(self, ruta: Path, nuevo_horizonte: bool = False, *, cambiar_precision: bool = False) -> None:
        """`nuevo_horizonte` acepta que `pasos` difiera del punto. La tasa de aprendizaje depende de
        `pasos` (el coseno se estira o se encoge), así que cambiarlo a mitad de entrenamiento hace
        saltar la tasa en el paso de reanudación; por eso hay que pedirlo y queda registrado."""
        punto = punto_control.cargar(ruta)
        anterior = json.loads(punto["configuracion"])
        actual = asdict(self.cfg)
        if anterior.get("sft", False) != actual["sft"]:
            raise ValueError("El SFT debe iniciarse desde los pesos base, no reanudar el preentrenamiento")
        linaje = punto.get("linaje_sft")
        if self.cfg.sft:
            if not isinstance(linaje, dict) or linaje.get("tokenizador_sha256") != self.sha_tokenizador_sft:
                raise ValueError("El punto SFT pertenece a otro tokenizador o no tiene linaje")
            afinacion.validar_sha256(linaje.get("punto_base_sha256"))
        # Solo se exige lo que cambiaría la trayectoria; alargar los intervalos es legítimo.
        # `trozo_perdida` cambia el orden de la suma de la entropía cruzada y con ello los últimos bits.
        lote_anterior = anterior.get("lote_global") or anterior["micro_lote"] * anterior["acumulacion"]
        if lote_anterior != self.cfg.muestras_por_paso:
            raise ValueError("El punto de control se hizo con otra configuración: lote_global")
        precision_cambiada = anterior["precision"] != actual["precision"]
        if precision_cambiada and not cambiar_precision:
            raise ValueError("El punto usa otra precisión. Pasa --cambiar-precision si es intencionado")
        for clave in ("modelo", "semilla", "contexto",
                      "lr", "lr_minimo_ratio", "calentamiento", "beta1", "beta2", "epsilon_adam",
                      "weight_decay", "recorte", "trozo_perdida"):
            if anterior[clave] != actual[clave]:
                raise ValueError(f"El punto de control se hizo con otra configuración: {clave}")
        horizonte_cambiado = anterior["pasos"] != actual["pasos"]
        if horizonte_cambiado and not nuevo_horizonte:
            raise ValueError(
                f"El punto de control se hizo con otro horizonte de pasos ({anterior['pasos']}, ahora "
                f"{actual['pasos']}): la tasa de aprendizaje saltaría. Pasa --nuevo-horizonte si es intencionado")
        if punto["huella_datos"] != self.conjunto.huella or punto["huella_muestras"] != self.conjunto.huella_muestras():
            raise ValueError("El punto de control pertenece a otros datos u otro orden de muestreo")
        pesos = self.modelo.pesos()
        if punto["pesos"].keys() != pesos.keys():
            raise ValueError("Los pesos del punto no coinciden con el modelo")
        with torch.no_grad():
            for nombre, p in pesos.items():
                p.copy_(punto["pesos"][nombre])
        optimizador = punto["optimizador"]
        for previo, grupo in zip(optimizador["param_groups"], self.optimizador.param_groups, strict=True):
            # El dispositivo actual decide dónde vive el contador de cada parámetro.
            previo["fused"] = grupo["fused"]
        self.optimizador.load_state_dict(optimizador)
        if self.escalador and punto["escalador"] and not precision_cambiada:
            self.escalador.load_state_dict(punto["escalador"])
        estado = punto["estado"]
        self.estado = Estado(**estado)
        if self.estado.tokens and "consumidos_por_fuente" not in estado:
            self.estado.consumidos_por_fuente["historico_sin_procedencia"] = self.estado.tokens
            self.estado.consumidos_por_idioma["historico_sin_procedencia"] = self.estado.tokens
        torch.set_rng_state(punto["rng"]["cpu"])
        rng_cuda = punto["rng"]["cuda"]
        if self.dispositivo.type == "cuda" and rng_cuda is not None and len(rng_cuda) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(rng_cuda)
        if huella_pesos(self.modelo) != punto["huella_pesos"]:
            raise ValueError("Los pesos restaurados no reproducen la huella del punto")
        self._guardado_en = self.estado.paso
        self.linaje_sft = linaje if self.cfg.sft else None
        if anterior["micro_lote"] != actual["micro_lote"]:
            self._registrar({"evento": "cambio_microlote", "paso": self.estado.paso,
                             "anterior": anterior["micro_lote"], "actual": actual["micro_lote"],
                             "lote_global": lote_anterior})
        if precision_cambiada:
            self._registrar({"evento": "cambio_precision", "paso": self.estado.paso,
                             "anterior": anterior["precision"], "actual": actual["precision"]})
        if horizonte_cambiado:
            self._registrar({"evento": "nuevo_horizonte", "paso": self.estado.paso,
                             "pasos_anterior": anterior["pasos"], "pasos_nuevo": actual["pasos"]})

    def exportar_gguf(self, destino: Path) -> None:
        from .exportar_gguf import exportar
        if not self.cfg.tokenizador:
            raise ValueError("La configuración no indica el tokenizador para exportar")
        exportar(destino, self.config_modelo, self.modelo.pesos_numpy(), Path(self.cfg.tokenizador))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    inicio = parser.add_mutually_exclusive_group()
    inicio.add_argument("--reanudar", action="store_true", help="Continúa desde el último punto de control")
    inicio.add_argument("--iniciar-desde", type=Path, help="SFT nuevo: copia exclusivamente pesos de un checkpoint local")
    parser.add_argument("--sha256-tokenizador-base", help="Huella original del BPE (requerida con --iniciar-desde)")
    parser.add_argument("--nuevo-horizonte", action="store_true",
                        help="Acepta reanudar con un `pasos` distinto del punto (la tasa de aprendizaje salta)")
    parser.add_argument("--cambiar-precision", action="store_true", help="Autoriza cambiar la precisión al reanudar")
    parser.add_argument("--cada-minutos", type=float, help="Intervalo adicional entre guardados")
    parser.add_argument("--hasta", type=int, help="Detiene el entrenamiento en este paso (guarda un punto)")
    parser.add_argument("--exportar-gguf", type=Path)
    args = parser.parse_args()
    configuracion = json.loads(args.config.read_text(encoding="utf-8"))
    if args.cada_minutos is not None:
        configuracion["cada_minutos"] = args.cada_minutos
    cfg = ConfigEntrenamiento(**configuracion)
    if cfg.sft and args.hasta is not None and not 1 <= args.hasta <= cfg.pasos:
        parser.error("--hasta debe estar dentro de 1..pasos del SFT")
    if cfg.sft and args.exportar_gguf is not None:
        destino = args.exportar_gguf
        if destino.exists() or destino.is_symlink() or not destino.resolve().is_relative_to(Path(cfg.salida).resolve()):
            parser.error("Exporta el SFT a un fichero nuevo dentro de su propia salida")
    if cfg.sft and not (args.reanudar or args.iniciar_desde):
        parser.error("Para SFT usa --iniciar-desde con el punto base, o --reanudar en la salida SFT")
    if args.iniciar_desde:
        if not cfg.sft or not args.sha256_tokenizador_base or args.nuevo_horizonte or args.cambiar_precision:
            parser.error("--iniciar-desde exige sft=true y --sha256-tokenizador-base; no es una reanudación")
        try:
            afinacion.validar_sha256(args.sha256_tokenizador_base)
            afinacion.validar_destinos(args.iniciar_desde, Path(cfg.salida), Path(cfg.espejo) if cfg.espejo else None)
        except (ValueError, OSError) as error:
            parser.error(str(error))
    elif args.sha256_tokenizador_base:
        parser.error("--sha256-tokenizador-base sólo se usa junto con --iniciar-desde")
    entrenador = Entrenador(cfg, salida_nueva=args.iniciar_desde is not None)
    if args.iniciar_desde:
        entrenador.iniciar_sft(args.iniciar_desde, args.sha256_tokenizador_base)
    if args.exportar_gguf:
        # Fallar aquí y no tras entrenar: la guarda de `exportar` saltaría al final de horas de cómputo.
        entrenador.config_modelo.exigir_c0("La exportación a GGUF qwen3")
    if args.reanudar:
        # Colab pierde el disco local al reciclar la sesión; el espejo puede ir por delante o ser el único.
        candidatos = [punto_control.ultimo(entrenador.salida)]
        if configuracion.get("espejo"):
            candidatos.append(punto_control.ultimo(Path(configuracion["espejo"])))
        validos = [p for p in candidatos if p is not None]
        if not validos:
            raise SystemExit("No hay ningún punto de control válido para reanudar")
        ultimo = max(validos, key=lambda p: p.name)
        if ultimo.parent != entrenador.salida:
            ultimo = punto_control.traer(ultimo, entrenador.salida)
        entrenador.restaurar(ultimo, args.nuevo_horizonte, cambiar_precision=args.cambiar_precision)
    interrumpido = False

    def solicitar_fin(_senal, _marco):
        nonlocal interrumpido
        interrumpido = True

    # Guardar a mitad de actualizar AdamW rompería la coherencia entre pesos y muestras.
    anterior_term = signal.signal(signal.SIGTERM, solicitar_fin)
    anterior_int = signal.signal(signal.SIGINT, solicitar_fin)
    try:
        entrenador.entrenar(args.hasta, detener=lambda: interrumpido)
    finally:
        signal.signal(signal.SIGTERM, anterior_term)
        signal.signal(signal.SIGINT, anterior_int)
    if args.exportar_gguf:
        entrenador.exportar_gguf(args.exportar_gguf)
    print(json.dumps({"paso": entrenador.estado.paso, "tokens": entrenador.estado.tokens,
                      "saltados": entrenador.estado.saltados, "huella_pesos": huella_pesos(entrenador.modelo)}))


if __name__ == "__main__":
    main()
