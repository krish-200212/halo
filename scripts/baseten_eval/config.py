from truss.base import truss_config
from truss_train import definitions

BASE_IMAGE = "pytorch/pytorch:2.7.0-cuda12.8-cudnn9-runtime"

runtime = definitions.Runtime(
    start_commands=["bash ./run.sh"],
    environment_variables={
        "HF_TOKEN": definitions.SecretReference(name="hf_access_token"),
    },
    cache_config=definitions.CacheConfig(enabled=True),
)

job = definitions.TrainingJob(
    name="gemma-spice-energy-20k-evaluation",
    image=definitions.Image(base_image=BASE_IMAGE),
    compute=definitions.Compute(
        accelerator=truss_config.AcceleratorSpec(
            accelerator=truss_config.Accelerator.A100,
            count=1,
        ),
    ),
    runtime=runtime,
)

training_project = definitions.TrainingProject(
    name="gemma-spice-energy-evaluation",
    job=job,
)