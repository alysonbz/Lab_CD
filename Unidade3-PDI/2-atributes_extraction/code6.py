from collections import deque
import cv2
import matplotlib.pyplot as plt
import numpy as np


def crescimento_de_regioes(img_bgr, semente, limiar=30):
    """Realiza o crescimento de regiões a partir de uma semente (x, y)

    usando busca em largura (BFS) e distância euclidiana de cor.
    """
    altura, largura, _ = img_bgr.shape
    x_inicial, y_inicial = semente

    # Máscara binária para marcar os pixels pertencentes ao objeto
    mascara = np.zeros((altura, largura), dtype=np.uint8)
    visitados = np.zeros((altura, largura), dtype=bool)

    # Cor de referência da semente (convertida para float para evitar overflow)
    cor_semente = img_bgr[y_inicial, x_inicial].astype(np.float32)

    # Fila para explorar os vizinhos (conectividade-8)
    fila = deque([(x_inicial, y_inicial)])
    visitados[y_inicial, x_inicial] = True
    mascara[y_inicial, x_inicial] = 255

    vizinhos = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ]

    while fila:
        x, y = fila.popleft()

        for dx, dy in vizinhos:
            nx, ny = x + dx, y + dy

            # Verifica se o vizinho está dentro dos limites da imagem
            if 0 <= nx < largura and 0 <= ny < altura and not visitados[ny, nx]:
                visitados[ny, nx] = True

                # Calcula a diferença de cor entre o pixel vizinho e a semente
                cor_atual = img_bgr[ny, nx].astype(np.float32)
                distancia = np.linalg.norm(cor_atual - cor_semente)

                if distancia <= limiar:
                    mascara[ny, nx] = 255
                    fila.append((nx, ny))

    return mascara


def main():
    # 1. Carrega a imagem (substitua pelo caminho da sua imagem)
    caminho_imagem = 'imagem.jpg'
    img_bgr = cv2.imread(caminho_imagem)

    if img_bgr is None:
        print(f"Erro: Não foi possível carregar '{caminho_imagem}'.")
        return

    # Pré-processamento opcional: filtro Gaussiano suaviza ruídos e melhora a segmentação
    img_suavizada = cv2.GaussianBlur(img_bgr, (5, 5), 0)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # 2. Captura do clique do mouse com Matplotlib
    plt.figure(figsize=(8, 6))
    plt.imshow(img_rgb)
    plt.title('Clique sobre o objeto que deseja segmentar')
    plt.axis('off')

    # Aguarda 1 clique do usuário
    pontos = plt.ginput(1, timeout=0)
    plt.close()

    if not pontos:
        print('Nenhum ponto selecionado.')
        return

    semente = (int(pontos[0][0]), int(pontos[0][1]))
    print(f'Semente capturada (x, y): {semente}')

    # 3. Executa o crescimento de regiões (ajuste o limiar conforme a imagem)
    mascara = crescimento_de_regioes(img_suavizada, semente, limiar=35)

    # 4. Aplica a máscara na imagem original (fundo preto + objeto na cor original)
    resultado_bgr = cv2.bitwise_and(img_bgr, img_bgr, mask=mascara)
    resultado_rgb = cv2.cvtColor(resultado_bgr, cv2.COLOR_BGR2RGB)

    # 5. Exibe e salva o resultado
    plt.figure(figsize=(8, 6))
    plt.imshow(resultado_rgb)
    plt.title('Objeto Segmentado')
    plt.axis('off')
    plt.show()

    cv2.imwrite('resultado_segmentado.png', resultado_bgr)


if __name__ == '__main__':
    main()
