ARG DEEPSTREAM_TAG=8.0-gc-triton-devel

FROM nvcr.io/nvidia/deepstream:${DEEPSTREAM_TAG}

ARG DEEPSTREAM_TAG
SHELL ["/bin/bash", "-c"]
ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /depth_anything_v3_deepstream

COPY . /depth_anything_v3_deepstream

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        cmake \
        build-essential \
        pkg-config \
        python3-pip \
    && rm -rf /var/lib/apt/lists/*
