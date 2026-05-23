import argparse
import json
import os
import time
from pathlib import Path

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError


# 1. Definir la estructura del JSON que queremos obtener
class BloqueTiempo(BaseModel):
    inicio: str = Field(description="Timestamp de inicio (ej. MM:SS o HH:MM:SS)")
    fin: str = Field(description="Timestamp de fin")
    resumen_bloque: str = Field(description="Qué ocurre o de qué se habla en este fragmento")


class ContextoVideo(BaseModel):
    titulo_estimado: str = Field(description="Un título descriptivo para el video")
    resumen_general: str = Field(description="Resumen completo de todo el video")
    temas_clave: list[str] = Field(description="Lista de los temas principales tratados")
    puntos_importantes: list[str] = Field(description="Conclusiones o datos clave extraídos")
    linea_temporal: list[BloqueTiempo] = Field(description="Desglose cronológico del video")


def procesar_video(
    ruta_video: Path,
    ruta_salida_json: Path,
    timeout_segundos: int = 1800,
    espera_segundos: int = 10,
):
    if not ruta_video.exists():
        raise FileNotFoundError(f"No se encontró el video: {ruta_video}")

    if not os.getenv("GEMINI_API_KEY"):
        raise EnvironmentError(
            "No se encontró GEMINI_API_KEY en variables de entorno."
        )

    ruta_salida_json.parent.mkdir(parents=True, exist_ok=True)

    # Inicializar el cliente (recoge automáticamente GEMINI_API_KEY del entorno)
    client = genai.Client()
    video_file = None

    try:
        print(f"Subiendo video: {ruta_video}...")
        # Subimos el video a la API de archivos de Google (ideal para archivos grandes)
        video_file = client.files.upload(file=str(ruta_video))
        print(f"Video subido. ID de archivo: {video_file.name}")

        # Los videos grandes necesitan unos momentos para ser procesados/indexados por Google
        print("Esperando a que el video termine de procesarse en el servidor...")
        inicio_espera = time.time()

        while video_file.state.name == "PROCESSING":
            if time.time() - inicio_espera > timeout_segundos:
                raise TimeoutError(
                    f"Tiempo de espera agotado ({timeout_segundos}s) procesando el video."
                )
            time.sleep(espera_segundos)
            video_file = client.files.get(name=video_file.name)
            print(".", end="", flush=True)

        if video_file.state.name == "FAILED":
            detalle_error = getattr(video_file, "error", None)
            detalle = getattr(detalle_error, "message", "Sin detalle")
            raise ValueError(f"El procesamiento del video falló: {detalle}")

        print("\nVideo listo. Analizando contexto y generando JSON...")

        # Prompt detallando qué queremos que analice
        prompt = """
        Analiza a fondo este video. Necesito que extraigas todo su contexto, 
        comprendiendo tanto el audio (lo que se dice) como el aspecto visual. 
        Genera un resumen detallado, identifica los temas principales y crea una línea 
        temporal con los momentos clave del video.
        """

        # Forzamos al modelo a responder siguiendo el esquema Pydantic (Structured Output)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=[video_file, prompt],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ContextoVideo,
                temperature=0.2,  # Temperatura baja para un análisis más preciso y menos creativo
            ),
        )

        # Validar y guardar JSON formateado
        data = json.loads(response.text)
        contexto = ContextoVideo.model_validate(data)

        with open(ruta_salida_json, "w", encoding="utf-8") as f:
            json.dump(contexto.model_dump(), f, ensure_ascii=False, indent=2)

        print(f"¡Hecho! Contexto guardado con éxito en: {ruta_salida_json}")

    except ValidationError as e:
        raise ValueError(f"La respuesta no cumple el esquema esperado: {e}") from e
    finally:
        # Limpieza: Eliminamos el archivo del servidor de Google una vez terminado
        if video_file is not None:
            try:
                print("Limpiando archivo del servidor...")
                client.files.delete(name=video_file.name)
            except Exception as e:
                print(f"Aviso: no se pudo eliminar el archivo remoto ({e})")


def construir_rutas(archivo_video: str) -> tuple[Path, Path]:
    base_dir = Path(__file__).resolve().parent
    carpeta_videos = base_dir / "videos"
    carpeta_json = base_dir / "archivos_JSON"

    ruta_video = carpeta_videos / archivo_video
    nombre_salida = f"{Path(archivo_video).stem}.json"
    ruta_salida_json = carpeta_json / nombre_salida

    return ruta_video, ruta_salida_json


# --- Ejecución principal ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analiza un video desde ./videos y genera JSON en ./archivos_JSON"
    )
    parser.add_argument(
        "archivo_video",
        help="Nombre del archivo de video dentro de la carpeta 'videos' (ej. clase1.mp4)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1800,
        help="Tiempo máximo (segundos) para esperar el procesamiento del video en Google",
    )

    args = parser.parse_args()

    try:
        ruta_video, ruta_salida_json = construir_rutas(args.archivo_video)
        procesar_video(ruta_video, ruta_salida_json, timeout_segundos=args.timeout)
    except Exception as e:
        print(f"Error: {e}")
        raise SystemExit(1)
