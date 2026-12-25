# Environment for the reasoning experiments: Slime's base image (Megatron-LM,
# SGLang, Ray, PyTorch) plus the task dependencies. apptainer.def builds the
# same environment for clusters without Docker.
#
#   docker build -t betabpo .
#   docker run --rm -it --gpus all --ipc=host --shm-size=16g \
#       --ulimit memlock=-1 --ulimit stack=67108864 \
#       -v "$PWD":/workspace betabpo
#
# The repository is mounted at /workspace rather than copied, so code changes
# and outputs stay on the host.
FROM slimerl/slime:v0.2.4

COPY requirements.txt /opt/reasoning-requirements.txt
RUN python3 -m pip install --no-cache-dir -r /opt/reasoning-requirements.txt \
    && mv /root/Megatron-LM /opt/Megatron-LM

ENV MEGATRON_DIR=/opt/Megatron-LM
WORKDIR /workspace
CMD ["bash"]
