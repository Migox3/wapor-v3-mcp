FROM condaforge/miniforge3:latest

LABEL org.opencontainers.image.title="wapor-v3-mcp"
LABEL org.opencontainers.image.description="FAO WaPOR v3 MCP Server & FastAPI Agro-Hydrological Backend"
LABEL org.opencontainers.image.licenses="MIT"

WORKDIR /app

COPY environment.yml /app/environment.yml
RUN mamba env create -f /app/environment.yml && \
    mamba clean -afy

ENV PATH="/opt/conda/envs/wapor2/bin:${PATH}"
ENV CONDA_DEFAULT_ENV="wapor2"
ENV PYTHONUNBUFFERED="1"

COPY . /app

EXPOSE 8000 8080

# By default run the FastAPI backend on loopback; override CMD for MCP stdio or streamable-http
CMD ["python", "api.py", "--host", "127.0.0.1", "--port", "8000"]
