FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
# The CPU build of torch: the GPU one is several GB and is not needed here.
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
    "$(grep '^torch==' requirements.txt)+cpu" \
 && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY data data
COPY behavior_sim behavior_sim
RUN useradd --create-home sim && mkdir /state && chown sim /state
USER sim
ENV PYTHONUNBUFFERED=1
EXPOSE 18100
# One process only: jobs live in memory.
CMD ["uvicorn", "behavior_sim.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "18100", "--no-access-log"]
