from pathlib import Path

from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DATA_YAML = PROJECT_DIR / "CamGuard_Person_Dataset" / "data.yaml"
OUTPUT_DIR = PROJECT_DIR / "training_results"


def main():
    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {DATA_YAML}. "
            "Ensure CamGuard_Person_Dataset/data.yaml is inside the project folder."
        )

    model = YOLO("yolov8n.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=20,
        imgsz=640,
        device="cpu",
        workers=0,
        project=str(OUTPUT_DIR),
        name="yolov8n_person_20epochs",
        save=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
