# NVIDIA megakernel versions in Docker images

On this branch, `docker/Dockerfile` builds Mega from the full 40-character SHA in
`docker/mega-release-ref.txt`, fetched from the `GLM53_MEGA_REPO` build argument
(default `https://github.com/nvjullin/sgl-nvidia-mega.git`). It ignores the
`SGL_NVIDIA_MEGA_REF` / `SGL_NVIDIA_MEGA_COMMIT` arguments that CI passes, so a CI
build and a local build of the same SGLang commit contain the same Mega commit. A
missing or malformed pin fails the build. The selected Mega revision is logged and
saved in `/sgl-workspace/sgl-nvidia-mega.commit` inside the image, and the build
fails if it differs from the pin.

To change Mega, put the new SHA in `docker/mega-release-ref.txt`, rebuild, and
validate the SGLang/Mega pair before using the image. The SHA must be reachable in
`GLM53_MEGA_REPO`.
