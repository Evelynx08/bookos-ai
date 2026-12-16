"""Dimensiones y presupuestos teóricos del Transformer de Zenith."""

from dataclasses import dataclass
from math import isfinite, prod

MIB = 2 ** 20
GIB = 2 ** 30


@dataclass(frozen=True)
class ConfigZenith:
    dim: int
    capas: int
    cabezas: int
    cabezas_kv: int
    dim_cabeza: int
    ffn: int
    vocabulario: int
    contexto: int = 2048
    theta: float = 1_000_000.0
    epsilon: float = 1e-6
    # Variantes del Ciclo 2.2 (A2-2). Los valores por defecto son C0: no añaden tensores ni cambian
    # una sola operación del modelo, y `es_c0` es lo que las guardas de exportación y presupuestos
    # comprueban. Todas son enteros o cadenas para que `asdict` y JSON ida y vuelta no cambien el valor
    # (una tupla volvería como lista y `restaurar` vería otro `modelo`).
    ventana: int = 0          # SWA: claves visibles por consulta en las capas locales; 0 = todo global
    periodo_global: int = 0   # la capa i es global si (i+1) % periodo == 0; el resto, local
    nope_global: bool = False  # las capas globales no aplican RoPE (RNoPE)
    canon: str = ""           # sitios Canon entre «ABCD» (A: tras attn_norm, B: sobre QKV, C: tras
                              # ffn_norm, D: sobre la puerta del FFN)
    nucleo_conv: int = 4      # núcleo de Canon y de la convolución con puertas
    atencion_cada: int = 0    # C5: 0 = todas atención; N > 0 = solo cada N-ésima, el resto conv. con puertas

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in (
            self.dim, self.capas, self.cabezas, self.cabezas_kv,
            self.dim_cabeza, self.ffn, self.vocabulario, self.contexto,
        )):
            raise ValueError("Las dimensiones deben ser enteros positivos")
        if self.cabezas % self.cabezas_kv or self.dim_cabeza % 2:
            raise ValueError("GQA exige grupos completos y RoPE exige pares de dimensiones")
        if not (isfinite(self.theta) and isfinite(self.epsilon)
                and self.theta > 0 and self.epsilon > 0):
            raise ValueError("Theta y epsilon deben ser finitos y positivos")
        if any(type(n) is not int or n < 0 for n in (self.ventana, self.periodo_global, self.atencion_cada)) \
                or type(self.nucleo_conv) is not int or self.nucleo_conv < 1:
            raise ValueError("ventana, periodo_global y atencion_cada son enteros >= 0; nucleo_conv >= 1")
        if type(self.nope_global) is not bool or type(self.canon) is not str:
            raise ValueError("nope_global es booleano y canon una cadena de sitios")
        # Ordenado para que «DA» y «AD» no sean dos configuraciones distintas del mismo modelo:
        # `restaurar` compara el `modelo` guardado y el orden de `formas()` fija el del optimizador.
        if self.canon != "".join(sorted(set(self.canon))) or not set(self.canon) <= set("ABCD"):
            raise ValueError("canon son sitios de «ABCD» sin repetir y en orden alfabético")
        # Un patrón sin efecto sería una variante que calcula lo mismo que C0 pero que `es_c0` rechaza.
        if (self.periodo_global > 0) != (self.ventana > 0 or self.nope_global):
            raise ValueError("periodo_global exige ventana o nope_global, y a la inversa")
        if self.ventana > 0 and (self.periodo_global == 1 or self.ventana >= self.contexto):
            raise ValueError("La ventana no recorta nada: todas las capas son globales o ventana >= contexto")
        # Sin `ventana == 0`: con ventana > 0 y periodo > capas la comprobación de coherencia de arriba
        # pasa, pero NoPE no tiene capa a la que aplicarse y el brazo sería SWA puro con otro nombre.
        if self.nope_global and self.periodo_global > self.capas:
            raise ValueError("nope_global sin capas globales no hace nada")
        if self.atencion_cada > 0 and (self.periodo_global > 0):
            raise ValueError("C5 (atencion_cada) no se combina con SWA ni NoPE")
        if self.atencion_cada == 1:
            raise ValueError("atencion_cada=1 deja todas las capas en atención: es C0")

    @property
    def es_c0(self) -> bool:
        return (self.ventana == 0 and self.periodo_global == 0 and not self.nope_global
                and not self.canon and self.atencion_cada == 0)

    def exigir_c0(self, uso: str) -> None:
        """Las rutas que solo modelan qwen3 (GGUF, referencia NumPy, presupuestos) rechazan variantes
        en vez de dar una cifra o un archivo que no corresponde al modelo entrenado."""
        if not self.es_c0:
            raise ValueError(f"{uso} solo modela C0; esta configuración es una variante del Ciclo 2.2")

    def capa_conv(self, capa: int) -> bool:
        """True si la mezcla temporal de la capa es la convolución con puertas de C5."""
        return self.atencion_cada > 0 and (capa + 1) % self.atencion_cada != 0

    def capa_global(self, capa: int) -> bool:
        return self.periodo_global == 0 or (capa + 1) % self.periodo_global == 0

    def capa_local(self, capa: int) -> bool:
        """Atención con ventana. En el brazo solo NoPE (`ventana == 0`) no hay capas locales: las no
        globales son atención completa con RoPE."""
        return self.ventana > 0 and not self.capa_global(capa)

    def formas(self) -> dict[str, tuple[int, ...]]:
        d, q, kv = self.dim, self.cabezas * self.dim_cabeza, self.cabezas_kv * self.dim_cabeza
        k = self.nucleo_conv
        formas = {"token_embd.weight": (self.vocabulario, d), "output_norm.weight": (d,)}
        canales_canon = {"a": d, "b": q + 2 * kv, "c": d, "d": self.ffn}
        for capa in range(self.capas):
            if self.capa_conv(capa):
                mezcla = {"attn_norm": (d,), "shortconv_in": (3 * d, d), "shortconv_conv": (d, k),
                          "shortconv_out": (d, d)}
            else:
                mezcla = {"attn_norm": (d,), "attn_q": (q, d), "attn_k": (kv, d),
                          "attn_v": (kv, d), "attn_output": (d, q),
                          "attn_q_norm": (self.dim_cabeza,), "attn_k_norm": (self.dim_cabeza,)}
            por_capa = {**mezcla, "ffn_norm": (d,), "ffn_gate": (self.ffn, d),
                        "ffn_up": (self.ffn, d), "ffn_down": (d, self.ffn)}
            for sitio in self.canon:
                # El sitio B vive dentro de la atención: una capa convolucional no tiene QKV.
                if not (sitio == "B" and self.capa_conv(capa)):
                    por_capa[f"canon_{sitio.lower()}"] = (canales_canon[sitio.lower()], k)
            formas.update((f"blk.{capa}.{nombre}.weight", forma) for nombre, forma in por_capa.items())
        return formas

    def parametros(self) -> int:
        return sum(prod(forma) for forma in self.formas().values())

    def estado_gdn(self, capas: int, nucleo: int = 4) -> int:
        """Escenario Qwen3.5: estado y cola de convolución en FP32, por sesión."""
        if not 0 <= capas <= self.capas or nucleo < 1:
            raise ValueError("Dimensiones de estado GDN inválidas")
        h = self.dim_cabeza
        return 4 * capas * (self.cabezas * h * h
                            + (nucleo - 1) * (2 * self.cabezas_kv + self.cabezas) * h)

    def memoria(self, contexto: int, capas_gdn: int = 0) -> dict[str, int]:
        self.exigir_c0("memoria()")
        if contexto < 1:
            raise ValueError("El contexto debe contener al menos un token")
        estado = self.estado_gdn(capas_gdn)
        p = self.parametros()
        return {
            "pesos_f32": 4 * p, "pesos_f16": 2 * p, "pesos_int4_ideal": (p + 1) // 2,
            "kv_f16": 2 * 2 * (self.capas - capas_gdn) * contexto * self.cabezas_kv * self.dim_cabeza,
            "estado_gdn_f32": estado,
            "adamw_f32_sin_activaciones": 16 * p,
        }


def _activaciones_por_token_y_capa(cfg: ConfigZenith) -> int:
    """Elementos que el backward conserva por token y capa sin recomputar: entrada, dos normas y
    su salida (4·dim); Q, su norma y su rotación (3·q); K igual (3·kv); V (kv); K y V repetidos por
    grupo y la salida de atención (3·q); y puerta, subida, SiLU y producto (4·ffn)."""
    q, kv = cfg.cabezas * cfg.dim_cabeza, cfg.cabezas_kv * cfg.dim_cabeza
    return 4 * cfg.dim + 6 * q + 4 * kv + 4 * cfg.ffn


def presupuesto_entrenamiento(cfg: ConfigZenith, contexto: int, micro_lote: int = 1,
                              recomputar: bool = False, trozo_perdida: int = 1024) -> dict[str, int]:
    """ESTIMACIÓN en bytes con tensores FP32. No incluye el contexto CUDA, el caché de asignaciones
    ni la fragmentación; sirve para dimensionar, no sustituye a una medición."""
    cfg.exigir_c0("presupuesto_entrenamiento()")
    p = cfg.parametros()
    tokens = micro_lote * contexto
    por_capa = _activaciones_por_token_y_capa(cfg)
    # Con recomputación solo se guarda la entrada de cada bloque y se rehace un bloque cada vez.
    elementos = tokens * (cfg.capas * cfg.dim + por_capa) if recomputar else tokens * cfg.capas * por_capa
    return {
        "pesos_f32": 4 * p, "gradientes_f32": 4 * p, "adamw_f32": 8 * p,
        "activaciones_f32": 4 * elementos,
        # Un trozo de logits en FP32 y su gradiente; el resto se recomputa en el backward.
        "logits_f32": 2 * 4 * trozo_perdida * cfg.vocabulario,
    }


def tabla_entrenamiento() -> str:
    filas = [
        "| Modelo | Parámetros | Pesos + gradientes + AdamW MiB | Activaciones 1×2048 sin recomputar MiB "
        "| Activaciones 1×2048 recomputando MiB | Logits por trozo MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for nombre, cfg in PRESETS.items():
        sin = presupuesto_entrenamiento(cfg, 2048)
        con = presupuesto_entrenamiento(cfg, 2048, recomputar=True)
        estado = sin["pesos_f32"] + sin["gradientes_f32"] + sin["adamw_f32"]
        filas.append(f"| {nombre} | {cfg.parametros()} | {estado / MIB:.2f} | {sin['activaciones_f32'] / MIB:.2f} "
                     f"| {con['activaciones_f32'] / MIB:.2f} | {sin['logits_f32'] / MIB:.2f} |")
    return "\n".join(filas)


PRESETS = {
    "125m": ConfigZenith(576, 30, 9, 3, 64, 1536, 32768),
    "400m": ConfigZenith(1024, 32, 16, 4, 64, 2816, 32768),
}

QWEN3_1_7B = ConfigZenith(2048, 28, 16, 8, 128, 6144, 151936)


def tabla_memoria() -> str:
    filas = [
        "| Modelo | Parámetros | FP32 MiB | FP16 MiB | INT4 ideal MiB | KV 2K MiB | KV 32K MiB | AdamW GiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for nombre, cfg in (*PRESETS.items(), ("Qwen3-1.7B", QWEN3_1_7B)):
        m = cfg.memoria(2048)
        pesos = " | ".join(f"{m[k] / MIB:.2f}" for k in ("pesos_f32", "pesos_f16", "pesos_int4_ideal"))
        filas.append(f"| {nombre} | {cfg.parametros()} | {pesos} | {m['kv_f16'] / MIB:.2f} | "
                     f"{cfg.memoria(32768)['kv_f16'] / MIB:.2f} | {m['adamw_f32_sin_activaciones'] / GIB:.2f} |")
    return "\n".join(filas)


def tabla_computo() -> str:
    filas = [
        "| Escenario | Tokens | FLOP aprox. | Días a 8–3 TFLOP/s |",
        "| --- | ---: | ---: | ---: |",
    ]
    for nombre, parametros, miles_millones in (
        ("125m", PRESETS["125m"].parametros(), 2), ("125m", PRESETS["125m"].parametros(), 10),
        ("400m", PRESETS["400m"].parametros(), 8), ("1.2B (hipótesis)", 1_200_000_000, 24),
    ):
        flops = 6 * parametros * miles_millones * 10**9
        dias = [flops / (tasa * 10**12 * 86400) for tasa in (8, 3)]
        filas.append(f"| {nombre} | {miles_millones} mil millones | {flops:.3e} | {dias[0]:.1f}–{dias[1]:.1f} |")
    return "\n".join(filas)


if __name__ == "__main__":
    print(tabla_memoria(), tabla_computo(), tabla_entrenamiento(), sep="\n\n")
