# AI Foundry

Herramienta local de código abierto para crear y entrenar modelos de IA sin programar. Estado: prototipo experimental.

## Windows
Instala Python 3.11, ejecuta Install.cmd y después Start.cmd. Para GPU NVIDIA, instala una distribución CUDA compatible de PyTorch siguiendo https://pytorch.org/get-started/locally/.

## Linux
```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python studio.py
```

## Studio
Selecciona un dataset TXT propio, elige un perfil de modelo y un archivo de checkpoint. Inicia el entrenamiento, pausa de forma segura y reanuda con la misma configuración y un número total de pasos mayor.

Los modelos iniciales son Transformers pequeños con tokenización de bytes. No equivalen a modelos comerciales de conversación. LoRA, importación de modelos externos y exportación GGUF aún no están disponibles.

No publiques datasets privados ni checkpoints sin revisar sus licencias.
