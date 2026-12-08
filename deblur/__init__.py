"""deblur -- uncertainty-aware image deblurring, built on nabla.

A separate application that *uses* the engine and changes nothing in it
(apart from ``nabla.nn.conv``, a general-purpose layer this project needed
and the engine should have had anyway).

The model makes two claims per pixel, not one:

* ``mean``   -- its best guess at the sharp value;
* ``sigma``  -- how far off it expects that guess to be.

The second number is the point. Blur destroys information, so any deblurrer
is partly *inventing* detail; the confidence map says where. See README.md.
"""

__all__ = ["imaging", "data", "model"]
