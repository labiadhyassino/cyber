FROM python:3.10-slim

WORKDIR /app

COPY requirements_docker.txt .
RUN pip install --no-cache-dir -r requirements_docker.txt

COPY . .

EXPOSE 8501

CMD ["/bin/bash", "-c", "cd src && python train_model.py && cd .. && streamlit run dashboard.py --server.address=0.0.0.0"]
