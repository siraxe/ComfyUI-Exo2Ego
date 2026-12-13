"""Native first-person video sizes, in (width, height) order."""

# Latents compress by 16 and the DiT patchifies 2x2, so the target needs 32 px sides; the
# aligned body4d/lattice references are rendered at half the output, so their evens
# require 64 px sides.
SIZE_MULTIPLE = 64


def output_dimensions(size):
    """Accept any width/height pair whose sides are positive multiples of 64 px."""
    if isinstance(size, (tuple, list)):
        if len(size) != 2:
            raise ValueError('Enter both a width and a height in pixels.')
        width, height = size
    else:
        width = height = size
    width, height = int(width), int(height)
    if width <= 0 or height <= 0 or width % SIZE_MULTIPLE or height % SIZE_MULTIPLE:
        raise ValueError('Width and height must be multiples of {} px. Try 512 x 512.'.format(SIZE_MULTIPLE))
    return width, height
