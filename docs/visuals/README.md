# Rebuild the artwork

Install Pillow in an isolated Python environment. From the repository root:

```sh
python docs/visuals/render.py --scene halyk --out docs/visuals
```

The renderer generates PNG posters and looping GIFs. The Python file holds the palettes, motion curves, geometry, and labels. Font fallbacks are defined at the top. Set `SAPOG_FONT_BOLD`, `SAPOG_FONT_REGULAR`, or `SAPOG_FONT_MONO` to use a local font file. No network is needed to render.
