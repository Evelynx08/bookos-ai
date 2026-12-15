import argparse
import json
from contextlib import nullcontext
from pathlib import Path

from zenith_lm.configuracion import PRESETS

from .casos import banco
from .evidencias import huella_archivo, huella_codigo, registrar
from .medida import (
    auditar_datos, base_local, comparar, efecto_reglas, huella_banco, medir,
    medir_resultados_herramienta, pedir_local,
)
from .vigilancia import vigilar

DATOS_ACTUALES = Path(__file__).resolve().parents[2] / "assistant" / "entrenamiento" / "datos.jsonl"


def main(argv=None):
    parser = argparse.ArgumentParser(description="ZenithBench 0.1: decisiones de herramientas sin ejecución")
    parser.add_argument("--modo", choices=("offline", "http"), default="offline")
    parser.add_argument("--base", default="http://127.0.0.1:1235/v1")
    parser.add_argument("--modelo", default="zenith-1.7b")
    parser.add_argument("--comparar-modelo")
    parser.add_argument("--base-comparacion", help="Otra dirección de loopback para el modelo de comparación")
    parser.add_argument("--repeticiones", type=int, default=3)
    parser.add_argument("--resultados-herramienta", action="store_true",
                        help="Evalúa también un segundo turno con un resultado de herramienta simulado")
    parser.add_argument("--datos", type=Path, default=DATOS_ACTUALES)
    parser.add_argument("--commit", help="Commit del código de producción utilizado")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evidencias", type=Path, help="JSONL individual de desarrollo")
    args = parser.parse_args(argv)
    if args.repeticiones < 1 or (args.modo != "http" and (args.comparar_modelo or args.resultados_herramienta)):
        parser.error("Usa repeticiones positivas y modo HTTP para comparar modelos o evaluar resultados de herramientas")
    if args.base_comparacion and not args.comparar_modelo:
        parser.error("La segunda dirección requiere un modelo de comparación")
    if args.evidencias and args.out and args.evidencias.resolve() == args.out.resolve():
        parser.error("Las evidencias y el informe agregado requieren rutas distintas")
    casos = banco()
    auditoria, fugas = auditar_datos(args.datos, casos)
    huella = huella_banco(casos)
    codigo = huella_codigo()

    def obtener(base, modelo, anotar):
        base = base_local(base)
        return medir(casos, fugas, lambda texto: pedir_local(base, modelo, texto), args.repeticiones, anotar)

    resultado = {
        "version": "0.1", "commit_produccion": args.commit, "huella_banco": huella, "huella_codigo": codigo,
        "modo": args.modo, "auditoria_datos": auditoria,
        "dimensionamiento": {
            n: {"parametros": cfg.parametros(), "memoria_contexto_2048_bytes": cfg.memoria(2048)}
            for n, cfg in PRESETS.items()
        },
        "casos": len(casos), "pendientes_revision_linguistica": sum(not c.revisado for c in casos),
    }
    def etiquetar(escribir, pasada, turno):
        if escribir is not None:
            return lambda fila: escribir({"tipo": "caso", "pasada": pasada, "turno": turno, **fila})

    try:
        evidencia = registrar(args.evidencias, casos, fugas, huella, codigo) if args.evidencias else nullcontext()
        with evidencia as escribir, vigilar() as vigilancia:
            principal = etiquetar(escribir, "principal", 1)
            if args.modo == "offline":
                resultado["superficies"], _ = medir(casos, fugas, anotar=principal)
            else:
                resultado["superficies"], pares = obtener(args.base, args.modelo, principal)
                resultado.update(modelo=args.modelo, repeticiones=args.repeticiones,
                                 efecto_reglas=efecto_reglas(casos, pares))
                if args.resultados_herramienta:
                    resultado["resultados_herramienta"] = medir_resultados_herramienta(
                        args.base, args.modelo, args.repeticiones, etiquetar(escribir, "principal", 2)
                    )
                if args.comparar_modelo:
                    base_comparacion = args.base_comparacion or args.base
                    informe, otros = obtener(base_comparacion, args.comparar_modelo,
                                             etiquetar(escribir, "comparacion", 1))
                    resultado["comparacion"] = {
                        "modelo": args.comparar_modelo, "superficies": informe,
                        "mcnemar": {s: comparar(pares[s], otros[s]) for s in ("modelo", "sistema")},
                    }
                    if args.resultados_herramienta:
                        resultado["comparacion"]["resultados_herramienta"] = medir_resultados_herramienta(
                            base_comparacion, args.comparar_modelo, args.repeticiones,
                            etiquetar(escribir, "comparacion", 2)
                        )
        resultado["vigilancia"] = vigilancia
        if args.evidencias:
            resultado["sha256_evidencias"] = huella_archivo(args.evidencias)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"No se pudo completar ZenithBench: {error}\n")
    salida = json.dumps(resultado, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(salida, encoding="utf-8")
        for superficie, idiomas in resultado["superficies"].items():
            for idioma, m in idiomas.items():
                print(f"{superficie}/{idioma}: {m['frases_siempre_correctas']}/{m['frases']}")
    else:
        print(salida, end="")


if __name__ == "__main__":
    main()
