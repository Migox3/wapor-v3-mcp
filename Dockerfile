FROM condaforge/miniforge3:26.9.4-2

WORKDIR /app

COPY environment.yml /app/environment.yml

RUN conda env create -f /app/environment.yml && \
    conda clean --all --yes

SHELL ["conda", "run", "-n", "wapor-mcp", "/bin/bash", "-c"]

COPY . /app

# Create non-root user and ensure runtime cache/logs directories are writable
RUN groupadd --system --gid 10001 wapor && \
    useradd --system --uid 10001 --gid 10001 --create-home --home-dir /home/wapor wapor && \
    mkdir -p /app/cache /app/logs && \
    chown -R wapor:wapor /app && \
    python -c "import server, wapor_core, wapor_client, weakpoints, validation_module; print('Standalone MCP imports verified:', len(server.mcp._tool_manager._tools), 'tools')"

ENV PATH="/opt/conda/envs/wapor-mcp/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HOME=/home/wapor

USER wapor

EXPOSE 8000

ENTRYPOINT ["python", "server.py"]
CMD []
