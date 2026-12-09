// The recipe schema for the browser bundle: the same object as schema/shader-backdrop-recipe.schema.json (test/backdrop.test.ts
// compares them). Edit the JSON file and copy it here.
export const BACKDROP_RECIPE_SCHEMA = {
  "$schema": "http://json-schema.org/draft-07/schema#",
  "$id": "shader-backdrop-recipe.schema.json",
  "title": "ShaderBackdrop recipe, schemaVersion 1",
  "description": "Recipe of the kit ShaderBackdrop: the recipe of the background generator render contract v1 (2026-12-09, with its same-day additions: English keys, CRT block, plaster subStyle, risograph fluid), written in the JSON Schema subset of schema/validate.mjs. The image depends only on (recipe, frame, fps, width, height). Kit difference: a missing film.grain.source means engine (the kit ScreenGrain is the single grain source); the generator's own default is generator. Unknown keys are allowed, as in the contract (it only grows).",
  "type": "object",
  "required": [
    "schemaVersion",
    "mode",
    "seed",
    "color",
    "texture",
    "light",
    "film",
    "motion"
  ],
  "definitions": {
    "hex": {
      "type": "string",
      "pattern": "^#[0-9a-fA-F]{6}$"
    },
    "unit": {
      "type": "number",
      "minimum": 0,
      "maximum": 1
    }
  },
  "properties": {
    "schemaVersion": {
      "type": "integer",
      "enum": [
        1
      ]
    },
    "generator": {
      "type": "string"
    },
    "mode": {
      "type": "string",
      "enum": [
        "plaster",
        "grid",
        "topo",
        "linen",
        "glass",
        "risograph"
      ]
    },
    "name": {
      "type": "string"
    },
    "presetId": {
      "type": [
        "string",
        "null"
      ]
    },
    "seed": {
      "type": "integer",
      "minimum": 0,
      "maximum": 4294967295,
      "description": "Texture variation offset and grain seed (grain seed = hashU32(seed, frame))."
    },
    "color": {
      "type": "object",
      "required": [
        "base",
        "pigment"
      ],
      "properties": {
        "base": {
          "type": "object",
          "required": [
            "palette",
            "second"
          ],
          "properties": {
            "palette": {
              "type": "array",
              "items": {
                "$ref": "#/definitions/hex"
              },
              "minItems": 3,
              "maxItems": 3,
              "description": "Roles per mode: contract section 4."
            },
            "second": {
              "$ref": "#/definitions/hex",
              "description": "Second colour (lower coat, grid line, contour line, weft, glass tint, ink B)."
            }
          }
        },
        "pigment": {
          "type": "object",
          "properties": {
            "hue": {
              "type": "number",
              "minimum": -180,
              "maximum": 180,
              "default": 0
            },
            "sat": {
              "type": "number",
              "minimum": 0,
              "maximum": 1.8,
              "default": 1
            },
            "val": {
              "type": "number",
              "minimum": -0.4,
              "maximum": 0.4,
              "default": 0
            },
            "undertone": {
              "type": "string",
              "enum": [
                "none",
                "lime",
                "clay",
                "slate",
                "oxide",
                "copper"
              ],
              "default": "none",
              "description": "Stable English undertone ids, in the order of the render core's UNDERTONE_KEYS (the kit maps them by position)."
            },
            "undertoneAmount": {
              "$ref": "#/definitions/unit",
              "default": 0
            },
            "mixSeed": {
              "type": [
                "integer",
                "null"
              ],
              "minimum": 0,
              "maximum": 4294967295
            }
          }
        },
        "resolved": {
          "type": "object",
          "description": "Output only; renderers recompute it from base + pigment and ignore it.",
          "properties": {
            "palette": {
              "type": "array",
              "items": {
                "$ref": "#/definitions/hex"
              },
              "minItems": 3,
              "maxItems": 3
            },
            "second": {
              "$ref": "#/definitions/hex"
            }
          }
        }
      }
    },
    "texture": {
      "type": "object",
      "properties": {
        "scale": {
          "type": "number",
          "minimum": 0.1,
          "maximum": 3,
          "default": 1
        },
        "detail": {
          "$ref": "#/definitions/unit",
          "default": 0.5
        },
        "p1": {
          "type": "number",
          "minimum": 0,
          "maximum": 1
        },
        "p2": {
          "type": "number",
          "minimum": 0,
          "maximum": 2,
          "description": "0..1 except risograph ink density 0..2."
        },
        "p3": {
          "$ref": "#/definitions/unit"
        },
        "p4": {
          "$ref": "#/definitions/unit"
        },
        "p5": {
          "type": "number",
          "minimum": 0,
          "maximum": 180,
          "description": "Degrees: risograph screen angle 0..90, plaster trowel angle 0..180."
        },
        "subStyle": {
          "type": "integer",
          "minimum": 0,
          "maximum": 9,
          "default": 0,
          "description": "Mode variant (contract section 4): grid 0..5, glass 0..2, risograph 0..3, plaster 0..1 (0 the original look, 1 marmorino). The default is 0, except for plaster: a plaster recipe without `texture.subStyle` renders marmorino (1); set 0 for the original look."
        },
        "frameStyle": {
          "type": "integer",
          "minimum": 0,
          "maximum": 9,
          "default": 0
        },
        "fluid": {
          "type": "object",
          "description": "Risograph fluid motion (contract section 12, additive): risograph sand-flow style (subStyle 0) only; missing or enabled false = off. Stateless: a function of the recipe and the texture time.",
          "properties": {
            "enabled": {
              "type": "boolean",
              "default": false
            },
            "speed": {
              "$ref": "#/definitions/unit",
              "default": 0.5
            },
            "curlScale": {
              "$ref": "#/definitions/unit",
              "default": 0.5,
              "description": "Eddy density (higher = smaller swirls)."
            },
            "viscosity": {
              "$ref": "#/definitions/unit",
              "default": 0.4
            },
            "mergeSplit": {
              "$ref": "#/definitions/unit",
              "default": 0.5
            }
          }
        }
      }
    },
    "light": {
      "type": "object",
      "properties": {
        "rig": {
          "type": "string",
          "enum": [
            "softbox",
            "dual",
            "topwash",
            "graze"
          ],
          "default": "softbox"
        },
        "exposure": {
          "type": "number",
          "minimum": 0.5,
          "maximum": 1.6,
          "default": 1
        },
        "contrast": {
          "$ref": "#/definitions/unit",
          "default": 0.45
        },
        "temperatureK": {
          "type": "number",
          "minimum": 2700,
          "maximum": 8500,
          "default": 5400
        },
        "haze": {
          "$ref": "#/definitions/unit",
          "default": 0.08
        },
        "anchor": {
          "type": [
            "object",
            "null"
          ],
          "required": [
            "x",
            "y"
          ],
          "properties": {
            "x": {
              "$ref": "#/definitions/unit"
            },
            "y": {
              "$ref": "#/definitions/unit"
            }
          },
          "default": null,
          "description": "Fixed key-light position in uv units (0..1, origin bottom-left, y up). null = the rig's own slow path (a function of time)."
        },
        "gobo": {
          "type": "object",
          "properties": {
            "type": {
              "type": "string",
              "enum": [
                "none",
                "window",
                "blinds",
                "leaf",
                "arch",
                "prism"
              ],
              "default": "none"
            },
            "strength": {
              "$ref": "#/definitions/unit",
              "default": 0.5
            },
            "size": {
              "type": "number",
              "minimum": 0.4,
              "maximum": 2.5,
              "default": 1
            },
            "softness": {
              "$ref": "#/definitions/unit",
              "default": 0.4
            }
          }
        },
        "dust": {
          "type": "boolean",
          "default": false
        }
      }
    },
    "film": {
      "type": "object",
      "properties": {
        "stock": {
          "type": "string",
          "enum": [
            "digital",
            "8mm",
            "16mm",
            "35mm",
            "65mm",
            "matte"
          ],
          "default": "35mm"
        },
        "grain": {
          "type": "object",
          "properties": {
            "amount": {
              "$ref": "#/definitions/unit",
              "default": 0.22
            },
            "source": {
              "type": "string",
              "enum": [
                "generator",
                "engine"
              ],
              "default": "engine",
              "description": "engine: the shader draws no grain (the kit ScreenGrain is the single grain source). generator: the shader draws grain seeded by hashU32(seed, frame). Kit default engine."
            }
          }
        },
        "halation": {
          "$ref": "#/definitions/unit",
          "default": 0.16
        },
        "vignette": {
          "$ref": "#/definitions/unit",
          "default": 0.22
        }
      }
    },
    "motion": {
      "type": "object",
      "properties": {
        "speed": {
          "type": "number",
          "minimum": 0,
          "maximum": 1.5,
          "default": 0.15,
          "description": "Base clock frame / fps * speed. Texture time = base clock * textureSpeed, light time = base clock * lightSpeed."
        },
        "textureSpeed": {
          "type": "number",
          "minimum": 0,
          "maximum": 4,
          "default": 1,
          "description": "Optional multiplier of the base clock for the texture motion (contract section 14, additive). 0 holds the texture still while the light keeps moving: a calm zone behind text. Missing = 1 (the single clock of earlier recipes)."
        },
        "lightSpeed": {
          "type": "number",
          "minimum": 0,
          "maximum": 4,
          "default": 1,
          "description": "Optional multiplier of the base clock for the light motion: rig drift, gobo sway, dust (contract section 14, additive). Missing = 1. Breathing follows the frame time, not this clock."
        },
        "breath": {
          "type": "object",
          "properties": {
            "enabled": {
              "type": "boolean",
              "default": true
            },
            "amount": {
              "type": "number",
              "minimum": 0,
              "maximum": 0.15,
              "default": 0.04
            },
            "periodSec": {
              "type": "number",
              "minimum": 2,
              "maximum": 30,
              "default": 9
            }
          }
        }
      }
    },
    "output": {
      "type": "object",
      "description": "Preview hints only; the engine renders at the composition size.",
      "properties": {
        "width": {
          "type": "integer",
          "minimum": 16
        },
        "height": {
          "type": "integer",
          "minimum": 16
        },
        "fps": {
          "type": "number",
          "exclusiveMinimum": 0
        }
      }
    },
    "crt": {
      "type": "object",
      "description": "CRT display treatment (contract section 11, additive). Optional: a missing block or enabled false renders with CRT off (the CRT uniforms are zero). Frame-deterministic: flicker is seeded by hashU32(seed ^ 0xC27, frame), the hum bar position is a function of time.",
      "properties": {
        "enabled": {
          "type": "boolean",
          "default": false
        },
        "enabledBy": {
          "type": [
            "string",
            "null"
          ],
          "enum": [
            "user",
            "preset",
            "suggestion",
            null
          ],
          "default": null,
          "description": "Who switched it on; null while off."
        },
        "scanlines": {
          "$ref": "#/definitions/unit",
          "default": 0.55
        },
        "lines": {
          "type": "number",
          "minimum": 120,
          "maximum": 1080,
          "default": 240,
          "description": "Scanlines per frame height."
        },
        "mask": {
          "type": "string",
          "enum": [
            "aperture",
            "slot",
            "shadow"
          ],
          "default": "aperture"
        },
        "maskStrength": {
          "$ref": "#/definitions/unit",
          "default": 0.35
        },
        "curvature": {
          "$ref": "#/definitions/unit",
          "default": 0.12
        },
        "edge": {
          "$ref": "#/definitions/unit",
          "default": 0.35
        },
        "bloom": {
          "$ref": "#/definitions/unit",
          "default": 0.4
        },
        "convergence": {
          "type": "number",
          "minimum": 0,
          "maximum": 2,
          "default": 0.35,
          "description": "R/B beam offset in px at 1080p."
        },
        "flicker": {
          "$ref": "#/definitions/unit",
          "default": 0
        },
        "roll": {
          "$ref": "#/definitions/unit",
          "default": 0
        }
      }
    }
  },
  "allOf": [
    {
      "if": {
        "properties": {
          "mode": {
            "const": "plaster"
          }
        },
        "required": [
          "mode"
        ]
      },
      "then": {
        "properties": {
          "texture": {
            "properties": {
              "subStyle": {
                "default": 1
              }
            }
          }
        }
      }
    }
  ]
} as const;
