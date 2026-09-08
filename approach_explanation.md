docker build -t pamg-cr-app -f .devcontainer/Dockerfile .
docker run --rm -v "./data:/app/data" -v "./models:/app/models" -v "./output:/app/output" pamg-cr-app python main.py
docker run --rm -v "./data:/app/data" -v "./models:/app/models" pamg-cr-app python evaluate_accuracy.py