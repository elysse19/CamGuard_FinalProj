from pathlib import Path

from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = Path(
    r"C:\Users\Flora Elysse Busa\OneDrive\Desktop\Learning Materials"
    r"\CSC 126\FINAL PROJECT MATERIAL\CamGuard_Person_Dataset"
)
DATA_YAML = DATASET_DIR / "data.yaml"
OUTPUT_DIR = PROJECT_DIR / "training_results"


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset configuration not found: {DATA_YAML}")

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=20,
        device="cpu",
        workers=0,
        project=str(OUTPUT_DIR),
        name="yolov8n_person_20epochs",
        save=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
