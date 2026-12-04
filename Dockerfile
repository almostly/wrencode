# Build the core with storage encryption, without model weights or development tools.
FROM python:3.15-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c AS build
COPY --from=ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never
WORKDIR /build
COPY pyproject.toml uv.lock README.md CHANGELOG.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable --extra encryption

FROM build AS agent-build
RUN uv sync --locked --no-default-groups --no-editable --extra encryption --extra strands --extra sandbox

FROM python:3.15-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c AS runtime
LABEL org.opencontainers.image.title="wrencode" \
      org.opencontainers.image.description="A portable coding agent harness" \
      org.opencontainers.image.source="https://github.com/almostly/wrencode"
RUN groupadd --gid 10001 wren \
    && useradd --uid 10001 --gid 10001 --create-home wren \
    && mkdir -p /workspace /state/config \
    && chown -R 10001:10001 /workspace /state
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    WRENCODE_CONFIG_DIR=/state/config \
    WRENCODE_WORKSPACE=/workspace
USER 10001:10001
WORKDIR /workspace
ENTRYPOINT ["wrencode"]
CMD ["--help"]

# Opt in to registered tools, Strands coordination and the Monty sandbox.
FROM runtime AS agents
COPY --from=agent-build /opt/venv /opt/venv

# Keep the default image small and dependency-light.
FROM runtime AS core
COPY --from=build /opt/venv /opt/venv
