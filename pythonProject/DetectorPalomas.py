from ultralytics import YOLO
import cv2

# =========================
# CONFIGURACIÓN INICIAL
# =========================

MODEL_PATH = r"H:\Proyectos\DetectorPalomasData\DetectorPalomas-Yolov11\pythonProject\best.pt"
CONF_MIN = 0.70  # 🔥 confianza mínima del 70%
SAVE_FOLDER = "capturas"


# =========================
# FUNCIONES AUXILIARES
# =========================

def cargar_modelo(ruta_modelo: str) -> YOLO:
    """Carga el modelo YOLOv8 desde la ruta indicada."""
    print("Cargando modelo YOLOv8...")
    modelo = YOLO(ruta_modelo)
    print("✓ Modelo cargado exitosamente")
    return modelo


def abrir_fuente_video(ruta_video: str = None) -> cv2.VideoCapture:
    """
    Abre la fuente de video. Si se pasa una ruta, abre el archivo de video.
    Si no, intenta abrir la cámara 0 o 1.
    """
    if ruta_video:
        print(f"🎬 Abriendo video desde archivo: {ruta_video}")
        cap = cv2.VideoCapture(ruta_video)
        if not cap.isOpened():
            print("❌ No se pudo abrir el video.")
            exit(1)
        print("✓ Video abierto correctamente")
        return cap

    # Si no hay ruta, usar cámara
    print("📷 Abriendo cámara...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ No se pudo abrir la cámara 0. Intentando con la cámara 1...")
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("❌ No se pudo abrir ninguna cámara.")
            exit(1)

    print("✓ Cámara abierta correctamente")
    return cap


def procesar_frame(modelo, frame, conf_min: float = 0.7):
    """Ejecuta la detección y devuelve el frame con resultados y conteo."""
    deteccion_valida = 0
    rendered_frame = frame.copy()

    results = modelo(frame, stream=True, conf=conf_min)

    for r in results:
        for box in r.boxes:
            conf = float(box.conf[0])
            if conf >= conf_min:
                deteccion_valida += 1
        rendered_frame = r.plot()  # Dibuja sobre el frame

    return rendered_frame, deteccion_valida


def guardar_captura(frame, contador):
    """Guarda una imagen del frame actual."""
    filename = f"{SAVE_FOLDER}/captura_{contador}.jpg"
    cv2.imwrite(filename, frame)
    print(f"📸 Captura guardada: {filename}")


# =========================
# PROGRAMA PRINCIPAL
# =========================

def main():
    model = cargar_modelo(MODEL_PATH)

    print("\n=== Detector de Palomas ===")
    print("1. Usar cámara en vivo")
    print("2. Analizar un video guardado")
    opcion = input("Selecciona una opción (1/2): ")

    video_path = None
    if opcion == "2":
        video_path = "palomasVideo.mp4"

    cap = abrir_fuente_video(video_path)
    frame_count = 0

    print("\nPresiona ESC para salir")
    print("Presiona 's' para guardar una captura\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Fin del video o error al capturar frame")
                break

            frame_count += 1

            # Detección
            rendered_frame, num_detecciones = procesar_frame(model, frame, CONF_MIN)

            # Mostrar texto con contador
            cv2.putText(rendered_frame,
                        f'Palomas detectadas: {num_detecciones}',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            cv2.imshow("Detector de Palomas - YOLOv8", rendered_frame)

            # Manejo de teclas
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                print("\n👋 Cerrando detector...")
                break
            elif key == ord('s'):
                guardar_captura(rendered_frame, frame_count)

    except KeyboardInterrupt:
        print("\n⚠️ Interrupción detectada (Ctrl+C)")
    except Exception as e:
        print(f"\n❌ Error: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("✓ Recursos liberados correctamente")


if __name__ == "__main__":
    main()
