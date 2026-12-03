"""Roda o projeto inteiro. Com --video, grava também os vídeos."""
import os
import subprocess
import sys
import time

RAIZ = os.path.dirname(os.path.abspath(__file__))
ETAPAS = [
    ("cena", ["simulacao/gerar_cena.py"]),
    ("parte_a", ["testes/parte_a_fk_validacao.py"]),
    ("parte_b", ["testes/parte_b_ik.py"]),
    ("parte_c", ["testes/parte_c_diferencial.py"]),
    ("singul", ["testes/parte_c_busca_singularidades.py"]),
    ("revisao", ["testes/evidencia_revisao.py"]),
    ("cenario1", ["cenarios/cenario1.py"]),
    ("cenario2", ["cenarios/cenario2.py"]),
    ("cenario3", ["cenarios/cenario3.py"]),
]


def main():
    video = "--video" in sys.argv
    os.makedirs(os.path.join(RAIZ, "figuras", "dados"), exist_ok=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    falhas = []
    for nome, cmd in ETAPAS:
        args = [sys.executable] + cmd + (["--video"] if video and nome.startswith("cenario") else [])
        t0 = time.time()
        r = subprocess.run(args, cwd=RAIZ, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log = os.path.join(RAIZ, "figuras", "dados", f"log_{nome}.txt")
        with open(log, "w", encoding="utf-8") as f:
            f.write(r.stdout + ("\n[stderr]\n" + r.stderr if r.stderr.strip() else ""))
        estado = "ok" if r.returncode == 0 else f"FALHOU (código {r.returncode})"
        print(f"[{nome:9s}] {estado:22s} {time.time() - t0:6.1f} s   -> {os.path.relpath(log, RAIZ)}")
        if r.returncode != 0:
            falhas.append(nome)
    print("\nTudo certo." if not falhas else f"\nEtapas com falha: {falhas}")
    return 0 if not falhas else 1


if __name__ == "__main__":
    sys.exit(main())
