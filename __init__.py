from . import render
from .story import PICTURE_SLOTS


def sampler_lists():
    try:
        import comfy.samplers
        return comfy.samplers.KSampler.SAMPLERS, comfy.samplers.KSampler.SCHEDULERS
    except ImportError:
        return ["euler"], ["simple"]


class H3LongVideos:
    CATEGORY = "H3 Long Videos"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "FLOAT", "INT", "STRING", "STRING")
    RETURN_NAMES = ("images", "audio", "fps", "frames", "info", "prompts")
    DESCRIPTION = ("Makes a long MiniMax H3 video with sound. Each paragraph of the prompt is one shot, the anchor is the "
                   "scene said in every shot, and each shot opens on the last one's final frame.")

    @classmethod
    def INPUT_TYPES(cls):
        samplers, schedulers = sampler_lists()
        optional = {
            "anchor": ("STRING", {"forceInput": True, "multiline": True,
                                  "tooltip": "The scene: place, light and look. Said in every shot so the video stays "
                                             "in one place."}),
            "character_memory": ("STRING", {"forceInput": True, "multiline": True,
                                            "tooltip": "One per line, Name: description. Items such as a hat, a "
                                                       "necklace or a bag go here too, written in lowercase. A "
                                                       "<picture n> tag gives that line picture_n. A line without a tag "
                                                       "uses none of picture_1 to picture_6: H3 makes a picture of a "
                                                       "person from the description, and an item has no picture."}),
        }
        for i in range(1, PICTURE_SLOTS + 1):
            optional["picture_%d" % i] = ("IMAGE", {"tooltip": "Picture for the character memory line tagged "
                                                               "<picture %d>. No other line uses it." % i})
        optional["place_picture"] = ("IMAGE", {"tooltip": "Picture of the place, shown to the model in every shot."})
        optional["first_frame"] = ("IMAGE", {"tooltip": "Picture the first shot opens on."})
        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "vae": ("VAE", {"tooltip": "The H3 video VAE."}),
                "audio_vae": ("VAE", {"tooltip": "The H3 audio VAE."}),
                "prompt": ("STRING", {"forceInput": True, "multiline": True,
                                      "tooltip": "The story. Each paragraph is one shot. Tags in brackets: [8s] length, "
                                                 "[new shot] fresh start, [from behind] [side] [front] [close-up] "
                                                 "[wide] camera, [inset: text] a small picture in the corner."}),
                "megapixels": ("FLOAT", {"default": render.NATIVE, "min": 0.1, "max": 4.0, "step": 0.01,
                                         "tooltip": "Picture size in millions of pixels. 1.03 is H3's own canvas "
                                                    "(1344x768 at 16:9). Each side is rounded to a multiple of 32."}),
                "aspect_ratio": (render.CHOICES, {"default": "16:9",
                                                  "tooltip": "Shape of the picture. 'first frame' takes the shape of "
                                                             "the connected first frame."}),
                "longest_shot": ("FLOAT", {"default": 8.0, "min": render.SHORTEST, "max": render.LONGEST, "step": 0.5,
                                           "tooltip": "Longest a shot may run, in seconds. Each shot is sized to what "
                                                      "its paragraph needs."}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF, "control_after_generate": True}),
                "steps": ("INT", {"default": 8, "min": 1, "max": 200}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}),
                "sampler_name": (samplers, {"default": "euler"}),
                "scheduler": (schedulers, {"default": "simple"}),
            },
            "optional": optional,
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    def run(self, model, clip, vae, audio_vae, prompt, megapixels, aspect_ratio, longest_shot, seed, steps, cfg,
            sampler_name, scheduler, anchor="", character_memory="", unique_id=None, place_picture=None,
            first_frame=None, **given):
        request = render.Request(
            model=model, clip=clip, vae=vae, audio_vae=audio_vae, prompt=prompt or "", anchor=anchor or "",
            character_memory=character_memory or "", megapixels=megapixels, aspect=aspect_ratio,
            longest=longest_shot, seed=seed, steps=steps, cfg=cfg, sampler=sampler_name, scheduler=scheduler,
            pictures=[given.get("picture_%d" % i) for i in range(1, PICTURE_SLOTS + 1)],
            place_picture=place_picture, first_frame=first_frame, node_id=unique_id)
        images, audio, info, prompts, frames = render.run(request)
        return (images, audio, float(render.FPS), frames, info, prompts)


class H3ShotLength:
    CATEGORY = "H3 Long Videos"
    FUNCTION = "run"
    RETURN_TYPES = ("FLOAT", "INT")
    RETURN_NAMES = ("seconds", "frames")
    DESCRIPTION = "Snaps seconds to a length H3 can make (17k + 5 frames at 24 fps)."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"seconds": ("FLOAT", {"default": 8.0, "min": render.SHORTEST, "max": render.LONGEST,
                                                   "step": 0.5})}}

    def run(self, seconds):
        frames = render.longest_frames(seconds)
        return (frames / render.FPS, frames)


class H3Overlay:
    CATEGORY = "H3 Long Videos"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    DESCRIPTION = ("Draws white text with a black outline over the frames: a timed title and a text watermark. Leave a "
                   "text empty to skip it. Times are at H3's 24 fps.")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "title": ("STRING", {"default": "", "multiline": True}),
                "title_position": (list(render.PLACES), {"default": "center"}),
                "title_size": ("FLOAT", {"default": 8.0, "min": 1.0, "max": 40.0, "step": 0.5,
                                         "tooltip": "Text height as a percent of the frame height."}),
                "title_opacity": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "title_start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1,
                                          "tooltip": "Seconds."}),
                "title_end": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 3600.0, "step": 0.1,
                                        "tooltip": "Seconds."}),
                "title_fade": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 10.0, "step": 0.1,
                                         "tooltip": "Seconds to fade in and out."}),
                "watermark": ("STRING", {"default": "", "multiline": False}),
                "watermark_position": (list(render.PLACES), {"default": "bottom-right"}),
                "watermark_size": ("FLOAT", {"default": 3.5, "min": 1.0, "max": 20.0, "step": 0.5,
                                             "tooltip": "Text height as a percent of the frame height."}),
                "watermark_opacity": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "font": (list(render.FONTS), {"default": "Arial"}),
                "outline": ("INT", {"default": 3, "min": 0, "max": 20, "tooltip": "Black outline width in pixels."}),
                "margin": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 25.0, "step": 0.5,
                                     "tooltip": "Distance from the edge as a percent of the frame height."}),
            }
        }

    def run(self, images, title, title_position, title_size, title_opacity, title_start, title_end, title_fade,
            watermark, watermark_position, watermark_size, watermark_opacity, font, outline, margin):
        count = images.shape[0]
        marks = [
            (title, title_position, title_size, render.strengths(count, title_start, title_end, title_fade,
                                                                 title_opacity)),
            (watermark, watermark_position, watermark_size, [watermark_opacity] * count),
        ]
        return (render.overlay(images, marks, margin, outline, font),)


NODE_CLASS_MAPPINGS = {
    "H3LongVideos": H3LongVideos,
    "H3ShotLength": H3ShotLength,
    "H3Overlay": H3Overlay,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3LongVideos": "H3 Long Videos",
    "H3ShotLength": "H3 Shot Length",
    "H3Overlay": "H3 Overlay",
}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
