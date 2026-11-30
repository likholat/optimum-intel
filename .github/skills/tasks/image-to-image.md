# Image to Image

Use these instructions when the requested task is `image-to-image`.

## Model analysis

Follow the `text-to-image` analysis for the shared components, then record the
image-conditioned path of the documented diffusers image-to-image pipeline:
image preprocessing (resize, normalization to `[-1, 1]`), the VAE encoder and
how its latents are scaled, shifted, and packed, how `strength` truncates the
timestep schedule, and where noise is added to the encoded image latents.

Confirm that the diffusers family actually provides an image-to-image pipeline
and that the checkpoint contains the VAE encoder weights it needs.

Use the documented diffusers pipeline class rather than forcing a
language-model `generate()` interface.

## Implementation

Map the pipeline in `optimum/intel/openvino/modeling_diffusion.py`: an
`OV<Name>Img2ImgPipeline` class, its entry in
`OV_IMAGE2IMAGE_PIPELINES_MAPPING`, and `SUPPORTED_OV_PIPELINES`. The export
must include `vae_encoder`; reuse the text-to-image export configs for the
other components.

## Repository tests

Add the architecture to `OVPipelineForImage2ImageTest.SUPPORTED_ARCHITECTURES`
in `tests/openvino/test_diffusion.py` and reuse the tiny model registered in
`tests/openvino/utils_tests.py`. Gate the entry on the diffusers version that
introduced the pipeline. Derive per-architecture call arguments inside the
shared `generate_inputs` helper.

Run targeted pytest selections for every modified test file and confirm that
each command selects at least one test.

## Tiny-model validation

Execute the real pipeline call with a prompt **and** an input image, for
example `pipe(prompt=..., image=image, strength=0.8, num_inference_steps=4)`,
and save the first output image. A VAE round-trip or a component-only forward
pass is not sufficient.

Verify that the decoded image is finite, has the expected height and width, is
**not constant**, and differs from the input image. Keep `strength *
num_inference_steps` at least 1, or no denoising step runs and the output is
just the reconstructed input. Pass a **fresh** generator to every call.

## End-to-end validation

```python
import torch
from diffusers.utils import load_image
from optimum.intel import OVPipelineForImage2Image

pipe = OVPipelineForImage2Image.from_pretrained("output_dir", device="CPU")
source = load_image(
    "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png"
)
image = pipe(
    prompt="a cat wearing a wizard hat",
    image=source,
    strength=0.8,
    num_inference_steps=20,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]
image.save("output.png")
```

Compare with the diffusers image-to-image pipeline for the same input image,
prompt, `strength`, steps, guidance scale, and seed. Verify that the output
follows both the input image and the prompt. Adapt the parameters from the
model-analysis report when the architecture documents a different
image-to-image contract.
