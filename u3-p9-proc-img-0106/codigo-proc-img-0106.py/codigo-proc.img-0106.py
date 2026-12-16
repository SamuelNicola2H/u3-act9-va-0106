
import cv2
import numpy as np
from pathlib import Path

# Samuel Nicola NC 0106
print("Samuel Nicola NC 0106")


# --------------------------------------------------
# 1. RUTAS DEL PROYECTO
# --------------------------------------------------

# Regresar a la carpeta principal del proyecto
CARPETA_PROYECTO = Path(__file__).resolve().parent.parent

CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales-0106"

CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img-0106"

RUTA_ORIGINAL = CARPETA_IMAGENES / "imagen-original-0106.jpeg"

RUTA_SECUNDARIA = CARPETA_IMAGENES / "imagen-secundaria-0106.jpeg"

# Crear carpeta de resultados
CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LEER LAS IMÁGENES ORIGINALES
# --------------------------------------------------

def leer_imagen_segura(ruta):
    if not ruta.exists():
        return None

    datos = np.fromfile(str(ruta), dtype=np.uint8)
    return cv2.imdecode(datos, cv2.IMREAD_COLOR)


imagen = leer_imagen_segura(RUTA_ORIGINAL)
imagen_b = leer_imagen_segura(RUTA_SECUNDARIA)

if imagen is None:
    raise FileNotFoundError(
        f"No se pudo leer la imagen principal: {RUTA_ORIGINAL}"
    )

if imagen_b is None:
    raise FileNotFoundError(
        f"No se pudo leer la imagen secundaria: {RUTA_SECUNDARIA}"
    )

alto, ancho = imagen.shape[:2]

# Ajustar tamaño de la segunda imagen
if imagen.shape[:2] != imagen_b.shape[:2]:
    imagen_b = cv2.resize(
        imagen_b,
        (ancho, alto),
        interpolation=cv2.INTER_AREA
    )

print("Imagen principal leída correctamente. 0106")
print("Ancho:", ancho, "píxeles")
print("Alto:", alto, "píxeles")


# --------------------------------------------------
# 3. FUNCIÓN PARA GUARDAR Y MOSTRAR RESULTADOS
# --------------------------------------------------

def guardar_mostrar(nombre, resultado):

    ruta = CARPETA_RESULTADOS / nombre

    extension = ruta.suffix

    exito, buffer = cv2.imencode(extension, resultado)

    if not exito:
        raise OSError(f"No se pudo guardar la imagen: {ruta}")

    buffer.tofile(str(ruta))

    print("Imagen guardada:", ruta.name)

    cv2.imshow(nombre, resultado)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# Imagen original
guardar_mostrar("00-imagen-original-0106.jpg", imagen)


# --------------------------------------------------
# 4. TRASLACIÓN
# --------------------------------------------------

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

imagen_trasladada = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto)
)

guardar_mostrar("01-traslacion-0106.jpg", imagen_trasladada)


# --------------------------------------------------
# 5. ROTACIÓN: 30, 45 Y 75 GRADOS
# --------------------------------------------------

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    imagen_rotada = cv2.warpAffine(
        imagen,
        matriz_rotacion,
        (ancho, alto)
    )

    guardar_mostrar(
        f"02-rotacion-{angulo}-grados-0106.jpg",
        imagen_rotada
    )


# --------------------------------------------------
# 6. VOLTEAR: HORIZONTAL Y VERTICAL
# --------------------------------------------------

# Volteo horizontal
imagen_horizontal = cv2.flip(imagen, 1)

guardar_mostrar(
    "03-volteo-horizontal-0106.jpg",
    imagen_horizontal
)

# Volteo vertical
imagen_vertical = cv2.flip(imagen, 0)

guardar_mostrar(
    "04-volteo-vertical-0106.jpg",
    imagen_vertical
)


# --------------------------------------------------
# 7. CIZALLAMIENTO: HORIZONTAL Y VERTICAL
# --------------------------------------------------

# Cizallamiento horizontal
factor_horizontal = 0.3

matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0]
])

imagen_cizallada_h = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_h,
    (ancho, alto)
)

guardar_mostrar(
    "05-cizallamiento-horizontal-0106.jpg",
    imagen_cizallada_h
)

# Cizallamiento vertical
factor_vertical = 0.3

matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0]
])

imagen_cizallada_v = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_v,
    (ancho, alto)
)

guardar_mostrar(
    "06-cizallamiento-vertical-0106.jpg",
    imagen_cizallada_v
)


# --------------------------------------------------
# 8. ESCALADO: ACERCAR Y ALEJAR
# --------------------------------------------------

# Acercar al 150 %
imagen_acercada = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

guardar_mostrar(
    "07-escalado-acercar-0106.jpg",
    imagen_acercada
)

# Alejar al 50 %
imagen_alejada = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

guardar_mostrar(
    "08-escalado-alejar-0106.jpg",
    imagen_alejada
)


# --------------------------------------------------
# 9. ARITMÉTICA DE IMÁGENES: PÍXEL A PÍXEL
# --------------------------------------------------

# SUMA
suma = cv2.add(imagen, imagen_b)

guardar_mostrar("09-suma-0106.jpg", suma)

# RESTA
resta = cv2.subtract(imagen, imagen_b)

guardar_mostrar("10-resta-0106.jpg", resta)

# MULTIPLICACIÓN
multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0
)

guardar_mostrar("11-multiplicacion-0106.jpg", multiplicacion)

# DIVISIÓN
divisor = np.where(
    imagen_b == 0,
    1,
    imagen_b
).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0
)

guardar_mostrar("12-division-0106.jpg", division)


# --------------------------------------------------
# 10. ENMASCARAMIENTO
# --------------------------------------------------

mascara = np.zeros(
    (alto, ancho),
    dtype=np.uint8
)

centro_mascara = (ancho // 2, alto // 2)

radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1
)

imagen_enmascarada = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara
)

guardar_mostrar(
    "13-enmascaramiento-0106.jpg",
    imagen_enmascarada
)


# --------------------------------------------------
# 11. FUSIÓN DE IMÁGENES
# --------------------------------------------------

imagen_fusionada = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0
)

guardar_mostrar(
    "14-fusion-0106.jpg",
    imagen_fusionada
)


# --------------------------------------------------
# 12. FINALIZAR
# --------------------------------------------------

print("\n¡Práctica terminada!")
print("Todos los resultados están en:")
print(CARPETA_RESULTADOS)

print("Samuel Nicola NC 0106")
