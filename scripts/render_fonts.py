"""Use a font with Vietnamese glyphs for the video overlay."""
from PIL import ImageFont


def sans_font(size, *, bold=False):
    for regular, heavy in (("LiberationSans-Regular", "LiberationSans-Bold"),
                           ("DejaVuSans", "DejaVuSans-Bold"), ("arial", "arialbd")):
        try:
            return ImageFont.truetype((heavy if bold else regular) + ".ttf", size)
        except OSError:
            continue
    raise OSError("Install Liberation Sans, DejaVu Sans or Arial to render Vietnamese text.")
