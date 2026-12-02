# NVIDIA megakernel versions in Docker images

On this branch, `docker/Dockerfile` builds Mega from the full 40-character SHA in
`docker/mega-release-ref.txt`, fetched from the `GLM53_MEGA_REPO` build argument
(default `https://github.com/sgl-project/sgl-nvidia-mega.git`, where branch
`glm53-agentx/consolidated` holds the pinned commit). It ignores the
`SGL_NVIDIA_MEGA_REF` / `SGL_NVIDIA_MEGA_COMMIT` arguments that CI passes, so a CI
build and a local build of the same SGLang commit contain the same Mega commit. A
missing or malformed pin fails the build. The selected Mega revision is logged and
saved in `/sgl-workspace/sgl-nvidia-mega.commit` inside the image.

To change Mega, put the new SHA in `docker/mega-release-ref.txt`, rebuild, and
validate the SGLang/Mega pair before using the image. The SHA must be reachable in
`GLM53_MEGA_REPO`.

`docker/Dockerfile.cu134` keeps its own Mega selection: an explicit
`SGL_NVIDIA_MEGA_REF`, else `SGL_NVIDIA_MEGA_COMMIT`, else Mega `main`.
