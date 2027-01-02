FROM ubuntu:26.04
SHELL ["/bin/bash", "-c"]

ARG SGLANG_REPO=https://github.com/sgl-project/sglang.git
ARG VER_SGLANG=main

RUN apt-get update && \
    apt-get full-upgrade -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install --no-install-recommends -y \
    ca-certificates \
    ffmpeg \
    git \
    curl \
    wget \
    vim \
    gcc \
    g++ \
    make \
    libssl-dev \
    libsqlite3-dev \
    libgoogle-perftools-dev \
    libtbb-dev \
    libnuma-dev \
    numactl

WORKDIR /opt

ENV UV_PYTHON_INSTALL_DIR=/usr/local/share/uv/python
RUN curl -LsSf https://astral.sh/uv/install.sh | sh && \
    mv /root/.local/bin/uv /root/.local/bin/uvx /usr/local/bin/ && \
    uv venv --python 3.12

# Only resolve PyTorch packages from the CPU wheel index.
ENV UV_TORCH_BACKEND=cpu

WORKDIR /sgl-workspace
RUN source /opt/.venv/bin/activate && \
    git clone "${SGLANG_REPO}" sglang && \
    cd sglang && \
    git fetch origin "${VER_SGLANG}" && \
    git checkout --detach FETCH_HEAD && \
    cd python && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install ".[diffusion]" && \
    cd sglang/kernels/aot && \
    cp pyproject_cpu.toml pyproject.toml && \
    uv pip install . && \
    uv pip install "sgl-eval==0.1.0"

ENV LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libtcmalloc.so.4:/usr/lib/x86_64-linux-gnu/libtbbmalloc.so:/opt/.venv/lib/libiomp5.so
ENV PATH="/opt/.venv/bin:$PATH"
RUN echo 'source /opt/.venv/bin/activate' >> /root/.bashrc

WORKDIR /sgl-workspace/sglang

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["/bin/bash"]
