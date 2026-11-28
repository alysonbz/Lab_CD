import cv2
import matplotlib.pyplot as plt
import numpy as np
from src.pdi_utils import load_soaps_image

# 1. Carregar a imagem original
imagem_original = load_soaps_image()

# Pré-processamento: Filtro Gaussiano para suavizar ruídos e texturas internas
imagem_suavizada = cv2.GaussianBlur(imagem_original, (5, 5), 0)

# Converter para o espaço de cores Lab (melhor para medir distância de cor perceptual)
imagem_lab = cv2.cvtColor(imagem_suavizada, cv2.COLOR_RGB2Lab).astype(np.float32)


def crescimento_de_regioes(img_lab, semente, limiar=25.0):
  """Aplica o algoritmo de crescimento de regiões a partir de uma semente (y, x)."""
  altura, largura, _ = img_lab.shape
  mascara = np.zeros((altura, largura), dtype=np.uint8)
  visitados = np.zeros((altura, largura), dtype=bool)

  y_inicial, x_inicial = semente
  cor_semente = img_lab[y_inicial, x_inicial]

  # Fila de pixels a serem avaliados (BFS - Busca em Largura)
  fila = [(y_inicial, x_inicial)]
  visitados[y_inicial, x_inicial] = True

  # Vizinhança-8 (inclui diagonais para evitar falhas nas bordas)
  vizinhos = [
      (-1, -1),
      (-1, 0),
      (-1, 1),
      (0, -1),
      (0, 1),
      (1, -1),
      (1, 0),
      (1, 1),
  ]

  while fila:
    y, x = fila.pop(0)
    mascara[y, x] = 255  # Marca o pixel como pertencente ao objeto

    for dy, dx in vizinhos:
      ny, nx = y + dy, x + dx

      # Verifica se está dentro dos limites da imagem e ainda não foi visitado
      if 0 <= ny < altura and 0 <= nx < largura and not visitados[ny, nx]:
        visitados[ny, nx] = True

        # Calcula a distância euclidiana entre a cor do pixel vizinho e a cor da semente
        distancia = np.linalg.norm(img_lab[ny, nx] - cor_semente)

        if distancia <= limiar:
          fila.append((ny, nx))

  return mascara


def ao_clicar(evento):
  """Callback acionado ao clicar com o mouse na imagem."""
  # Verifica se o clique foi dentro dos eixos da imagem
  if evento.inaxes is not None and evento.xdata is not None:
    x = int(round(evento.xdata))
    y = int(round(evento.ydata))
    print(f"Semente selecionada nas coordenadas: (x={x}, y={y})")

    # Executa a segmentação (ajuste o 'limiar' se pegar fundo demais ou faltar partes)
    mascara = crescimento_de_regioes(imagem_lab, (y, x), limiar=25.0)

    # Pós-processamento: Fechamento morfológico para tapar pequenos buracos internos
    kernel = np.ones((5, 5), np.uint8)
    mascara_limpa = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)

    # Cria imagem preta e aplica a máscara para manter o objeto na cor original
    resultado = np.zeros_like(imagem_original)
    resultado[mascara_limpa == 255] = imagem_original[mascara_limpa == 255]

    # Exibe o resultado final
    plt.figure("Objeto Segmentado")
    plt.imshow(resultado)
    plt.title(f"Objeto Segmentado (Semente: x={x}, y={y})")
    plt.axis("off")
    plt.show()


# 2. Configurar a janela interativa para captura do clique
fig, ax = plt.subplots()
ax.imshow(imagem_original)
ax.set_title("Clique sobre o sabonete que deseja segmentar")
plt.axis("off")

# Conecta o evento de clique do mouse à função
fig.canvas.mpl_connect("button_press_event", ao_clicar)
plt.show()
import cv2
import matplotlib.pyplot as plt
import numpy as np
from src.pdi_utils import load_soaps_image

# 1. Carregar a imagem original
imagem_original = load_soaps_image()

# Pré-processamento: Filtro Gaussiano para suavizar ruídos e texturas internas
imagem_suavizada = cv2.GaussianBlur(imagem_original, (5, 5), 0)

# Converter para o espaço de cores Lab (melhor para medir distância de cor perceptual)
imagem_lab = cv2.cvtColor(imagem_suavizada, cv2.COLOR_RGB2Lab).astype(np.float32)


def crescimento_de_regioes(img_lab, semente, limiar=25.0):
  """Aplica o algoritmo de crescimento de regiões a partir de uma semente (y, x)."""
  altura, largura, _ = img_lab.shape
  mascara = np.zeros((altura, largura), dtype=np.uint8)
  visitados = np.zeros((altura, largura), dtype=bool)

  y_inicial, x_inicial = semente
  cor_semente = img_lab[y_inicial, x_inicial]

  # Fila de pixels a serem avaliados (BFS - Busca em Largura)
  fila = [(y_inicial, x_inicial)]
  visitados[y_inicial, x_inicial] = True

  # Vizinhança-8 (inclui diagonais para evitar falhas nas bordas)
  vizinhos = [
      (-1, -1),
      (-1, 0),
      (-1, 1),
      (0, -1),
      (0, 1),
      (1, -1),
      (1, 0),
      (1, 1),
  ]

  while fila:
    y, x = fila.pop(0)
    mascara[y, x] = 255  # Marca o pixel como pertencente ao objeto

    for dy, dx in vizinhos:
      ny, nx = y + dy, x + dx

      # Verifica se está dentro dos limites da imagem e ainda não foi visitado
      if 0 <= ny < altura and 0 <= nx < largura and not visitados[ny, nx]:
        visitados[ny, nx] = True

        # Calcula a distância euclidiana entre a cor do pixel vizinho e a cor da semente
        distancia = np.linalg.norm(img_lab[ny, nx] - cor_semente)

        if distancia <= limiar:
          fila.append((ny, nx))

  return mascara


def ao_clicar(evento):
  """Callback acionado ao clicar com o mouse na imagem."""
  # Verifica se o clique foi dentro dos eixos da imagem
  if evento.inaxes is not None and evento.xdata is not None:
    x = int(round(evento.xdata))
    y = int(round(evento.ydata))
    print(f"Semente selecionada nas coordenadas: (x={x}, y={y})")

    # Executa a segmentação (ajuste o 'limiar' se pegar fundo demais ou faltar partes)
    mascara = crescimento_de_regioes(imagem_lab, (y, x), limiar=25.0)

    # Pós-processamento: Fechamento morfológico para tapar pequenos buracos internos
    kernel = np.ones((5, 5), np.uint8)
    mascara_limpa = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, kernel)

    # Cria imagem preta e aplica a máscara para manter o objeto na cor original
    resultado = np.zeros_like(imagem_original)
    resultado[mascara_limpa == 255] = imagem_original[mascara_limpa == 255]

    # Exibe o resultado final
    plt.figure("Objeto Segmentado")
    plt.imshow(resultado)
    plt.title(f"Objeto Segmentado (Semente: x={x}, y={y})")
    plt.axis("off")
    plt.show()


# 2. Configurar a janela interativa para captura do clique
fig, ax = plt.subplots()
ax.imshow(imagem_original)
ax.set_title("Clique sobre o sabonete que deseja segmentar")
plt.axis("off")

# Conecta o evento de clique do mouse à função
fig.canvas.mpl_connect("button_press_event", ao_clicar)
plt.show()
