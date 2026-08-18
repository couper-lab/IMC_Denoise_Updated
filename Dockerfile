FROM python:3.10-slim-bookworm

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/imc-denoise

COPY . .

RUN python -m pip install --upgrade pip && \
    python -m pip install -r docker/requirements.txt && \
    python -m pip install -e ".[examples]"

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

