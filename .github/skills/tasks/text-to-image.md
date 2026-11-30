# Text to Image

Use these instructions when the requested task is `text-to-image`.

## Model analysis

Inspect `model_index.json` and record the pipeline `_class_name` and the class
of every component: text encoders and tokenizers, the denoiser (`unet` or
`transformer`), `vae`, and `scheduler`. Record the latent layout (4D UNet
latents or packed transformer sequences), the VAE scale factor and patch size,
`scaling_factor` / `shift_factor`, the text-encoder hidden state the denoiser
consumes, and any extra denoiser inputs such as pooled embeddings, time ids,
positional ids, or a guidance embedding.

Record which `__call__` arguments switch on extra denoising passes —
classifier-free guidance, true CFG, negative prompts — and their default values
**in the installed diffusers version**. These defaults decide what a
default-settings comparison actually exercises.

Use the documented diffusers pipeline class rather than forcing a
language-model `generate()` interface.

## Implementation

Map the pipeline in `optimum/intel/openvino/modeling_diffusion.py`: an
`OV<Name>Pipeline` class, its entry in `OV_TEXT2IMAGE_PIPELINES_MAPPING`, and
`SUPPORTED_OV_PIPELINES`. Reuse the existing `OVModelTextEncoder`,
`OVModelUnet` / `OVModelTransformer`, `OVModelVaeEncoder` and
`OVModelVaeDecoder` parts when their inputs and outputs match. Add export
configs for new components in `optimum/exporters/openvino/model_configs.py`
next to the closest existing diffusion config, and wire them through
`get_diffusion_models_for_export_ext()` in
`optimum/exporters/openvino/convert.py` when the component split differs.

Export `vae_encoder` as well whenever the diffusers family has an
image-to-image variant, so that the same export also serves `image-to-image`.

## Repository tests

Add the architecture to `OVPipelineForText2ImageTest.SUPPORTED_ARCHITECTURES`
in `tests/openvino/test_diffusion.py`, the tiny model to `MODEL_NAMES` in
`tests/openvino/utils_tests.py`, and the expected INT8 node counts per
component to the quantization expectations in the same file. Gate the entry on
the diffusers version that introduced the pipeline.

Derive per-architecture call arguments inside the shared `generate_inputs`
helper rather than in individual tests, so one override reaches the shape,
reproducibility, and static-shape tests that also invoke the pipeline.

Run targeted pytest selections for every modified test file and confirm that
each command selects at least one test.

## Tiny-model validation

Execute the real pipeline call from a text prompt, for example
`pipe(prompt=..., height=64, width=64, num_inference_steps=2)`, and save the
first output image. Loading, saving, conversion, or a component-only forward
pass is not sufficient.

Verify that the decoded image is finite, has the expected height and width,
and is **not constant**: a broken export very often returns a uniform image,
which satisfies a finite/non-empty check.

Keep height and width divisible by the VAE scale factor times the patch size,
or the pipeline silently rounds them. Pass a **fresh** generator to every call;
generators are consumed, so reusing one makes the second call diverge for
reasons unrelated to the export.

## End-to-end validation

```python
import torch
from optimum.intel import OVPipelineForText2Image

pipe = OVPipelineForText2Image.from_pretrained("output_dir", device="CPU")
image = pipe(
    prompt="a photo of a cat sitting on a sofa",
    num_inference_steps=20,
    generator=torch.Generator("cpu").manual_seed(42),
).images[0]
image.save("output.png")
```

Compare with the diffusers pipeline for the same prompt, size, steps, guidance
scale, and seed. Verify that the image is created successfully and matches the
reference visually. Adapt the parameters from the model-analysis report when
the architecture documents a different text-to-image contract.
