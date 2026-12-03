"""Ray Serve + FastAPI 推理服务：动态批处理（serve.batch）+ 异步预处理。

运行方式：python -m e2e.serving.serve
"""
import io
import torch

import asyncio
from PIL import Image
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, UploadFile, File
from fastapi.exceptions import HTTPException
from ray import serve

from e2e.serving.ops import load_model, compose

from typing import List


def get_ray_arch(app: FastAPI):

    @serve.deployment(max_ongoing_requests=8)
    @serve.ingress(app)
    class Serve:

        @serve.batch(max_batch_size=8, batch_wait_timeout_s=.5)
        async def enhance(
            self,
            images: List[Image.Image],
        ):
            proc = []
            for image in images:
                try:
                    # convert sync func to async(compose preprocess), prevent block event loop
                    proc.append(await asyncio.to_thread(app.state.compose, image))
                except Exception:
                    proc.append(None)


            valid = [p for p in proc if p is not None]

            def infer():
                return app.state.model(torch.stack(valid, 0))

            iterator = iter(
                # convert sync func to async(forward pass), prevent block event loop
                await asyncio.to_thread(infer) if valid else []
            )

            outs = []
            for p in proc:
                outs.append(
                    {"index": next(iterator).argmax().item()} if p is not None else {
                        "error": "preprocess failed, check image"
                    }
                )

            return outs


        async def decode(
            self,
            image: UploadFile,
        ):
            try:
                image = Image.open(io.BytesIO(await image.read()))
                image = image.convert("RGB")
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=str(e),
                )
            return image


        @app.post("/restore")
        async def restore(
                self,
                request: Request,
                file: UploadFile = File(...),
        ):
            image = await self.decode(file)

            return await self.enhance(image)

    return Serve


def run_serve():

    @asynccontextmanager
    async def lifespan(app):
        app.state.model = load_model()
        app.state.compose = compose
        yield
        del app.state.model
        del app.state.compose

    app = FastAPI(lifespan=lifespan)

    serve.run(get_ray_arch(app).bind(), name="inference")


if __name__ == "__main__":
    run_serve()
