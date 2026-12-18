"""Converte imagens do Hotel-ID em atributos tabulares e embeddings ResNet50."""

import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
from tqdm import tqdm


EMBEDDING_PREFIX = "resnet_embedding_"
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    """Define os caminhos do ZIP de entrada e dos arquivos gerados."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip-path",
        type=Path,
        required=True,
        help="Path to the Kaggle Hotel-ID competition ZIP file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "dados",
        help="Directory for extracted images and generated CSV files.",
    )
    return parser.parse_args()


def get_image_metadata(zip_path):
    """Lista as imagens de treino e extrai hotel e nome do arquivo."""
    records = []
    with zipfile.ZipFile(zip_path) as archive:
        for path in archive.namelist():
            if path.startswith("train_images/") and not path.endswith("/"):
                parts = path.split("/")
                if len(parts) == 3:
                    records.append(
                        {
                            "zip_path": path,
                            "hotel_id": parts[1],
                            "image_id": parts[2],
                        }
                    )

    if not records:
        raise ValueError(f"No images found under train_images/ in {zip_path}")
    return pd.DataFrame(records)


def sample_images(metadata, sample_size=40, hotel_count=50):
    """Seleciona os hotéis mais frequentes e uma amostra equilibrada por hotel."""
    top_hotels = metadata["hotel_id"].value_counts().head(hotel_count).index
    filtered = metadata[metadata["hotel_id"].isin(top_hotels)]
    hotel_counts = filtered.groupby("hotel_id").size()
    insufficient = hotel_counts[hotel_counts < sample_size]
    if not insufficient.empty:
        raise ValueError(
            f"Cannot sample {sample_size} images from every selected hotel; "
            f"{len(insufficient)} hotels have too few images."
        )

    return (
        filtered.groupby("hotel_id")
        .sample(n=sample_size, random_state=42)
        .reset_index(drop=True)
    )


def extract_sample(zip_path, sample, output_dir):
    """Extrai do ZIP somente as imagens selecionadas e salva os metadados."""
    image_dir = output_dir / "sample_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    target_paths = set(sample["zip_path"])

    with zipfile.ZipFile(zip_path) as archive:
        for file_info in archive.infolist():
            if file_info.filename in target_paths:
                archive.extract(file_info, image_dir)

    sample.to_csv(output_dir / "amostra_2000_hoteis.csv", index=False)
    return image_dir


def get_dominant_color_name(blue, green, red):
    """Classifica a cor média da imagem em uma categoria descritiva."""
    if red > 180 and green > 180 and blue > 180: return "Branco/Claro"
    if red < 70 and green < 70 and blue < 70: return "Escuro/Preto"
    if red > green + 25 and red > blue + 25: return "Tons_Quentes_Vermelho"
    if blue > red + 20 and blue > green + 20: return "Tons_Frios_Azul"
    return "Neutro/Bege_Madeira"


def extract_features(sample, image_dir):
    """Extrai atributos visuais e embeddings ResNet50 para a modelagem."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resnet = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    resnet = torch.nn.Sequential(*list(resnet.children())[:-1]).to(device)
    resnet.eval()

    # Redimensiona e normaliza as imagens conforme o pré-treino ImageNet da ResNet50.
    preprocess = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    records = []
    embeddings = []
    for _, row in tqdm(sample.iterrows(), total=len(sample)):
        image_path = image_dir / "train_images" / str(row["hotel_id"]) / str(
            row["image_id"]
        )
        image_bgr = cv2.imread(str(image_path))
        if image_bgr is None:
            continue

        # Calcula características tradicionais da imagem mantidas na versão anterior.
        height, width, _ = image_bgr.shape
        image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        image_hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        edges = cv2.Canny(image_gray, 100, 200)
        blue, green, red = np.mean(image_bgr, axis=(0, 1))

        # Gera o vetor ResNet50 de 2048 dimensões; a seleção ocorre na modelagem.
        pil_image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        input_tensor = preprocess(pil_image).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = resnet(input_tensor).squeeze().cpu().numpy()
        embeddings.append(embedding)

        orientation = (
            "Paisagem" if width > height else "Retrato" if height > width else "Quadrada"
        )
        records.append(
            {
                "image_id": row["image_id"],
                "orientacao_foto": orientation,
                "paleta_cor_dominante": get_dominant_color_name(
                    blue, green, red
                ),
                "largura_px": width,
                "altura_px": height,
                "aspect_ratio": round(width / height, 3),
                "brilho_medio": round(float(np.mean(image_gray)), 2),
                "contraste": round(float(np.std(image_gray)), 2),
                "saturacao_media": round(float(np.mean(image_hsv[:, :, 1])), 2),
                "densidade_bordas": round(float(np.sum(edges > 0) / (width * height)), 4),
                "target_hotel_id": f"Rede_{row['hotel_id']}",
            }
        )

    if not records:
        raise ValueError(f"No readable images found in {image_dir}")

    # Associa cada embedding à linha correspondente e o mantém como colunas numéricas.
    # A seleção de embeddings ocorre no pipeline de modelagem dentro de cada fold.
    features = pd.DataFrame(records)
    embedding_matrix = np.asarray(embeddings)
    if len(features) != len(embedding_matrix):
        raise RuntimeError("The number of image records and embeddings does not match.")

    embedding_columns = [
        f"{EMBEDDING_PREFIX}{index + 1:04d}"
        for index in range(embedding_matrix.shape[1])
    ]
    embedding_df = pd.DataFrame(embedding_matrix, columns=embedding_columns)
    features = pd.concat([features.reset_index(drop=True), embedding_df], axis=1)

    # Mantém os valores ausentes artificiais nas características não-embedding,
    # permitindo que o pré-processador os trate durante a validação.
    np.random.seed(42)
    for column in ["paleta_cor_dominante", "saturacao_media"]:
        mask = np.random.rand(len(features)) < 0.05
        features.loc[mask, column] = np.nan

    return features


def main():
    """Executa a extração e grava a tabela de atributos."""
    args = parse_args()
    if not args.zip_path.is_file():
        raise FileNotFoundError(f"Dataset ZIP not found: {args.zip_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metadata = get_image_metadata(args.zip_path)
    print("Total de imagens disponíveis:", len(metadata))

    sample = sample_images(metadata)
    image_dir = extract_sample(args.zip_path, sample, args.output_dir)
    print(f"Amostra pronta: {len(sample)} imagens selecionadas.")

    dataset = extract_features(sample, image_dir)
    output_path = args.output_dir / "dataset_hoteis_tabular.csv"
    dataset.to_csv(output_path, index=False)
    print("Tabela gerada com sucesso! Dimensões:", dataset.shape)
    print("Valores faltantes por coluna:")
    print(dataset.isnull().sum()[dataset.isnull().sum() > 0])
    print(f"Dataset salvo em: {output_path}")


if __name__ == "__main__":
    main()
