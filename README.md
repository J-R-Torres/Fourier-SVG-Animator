# Fourier-SVG-Animator

Generate animated GIFs that progressively reconstruct SVG shapes using truncated Fourier series.  
The script samples SVG paths, computes Fourier coefficients, and renders frame-by-frame approximations to create a smooth drawing animation.

This project is useful for visualizing Fourier decomposition of shapes and creating math-style drawing animations.

## Features

- Samples paths directly from SVG files
- Normalizes and centers shapes automatically
- Computes Fourier series coefficients per path
- Animates increasing/decreasing Fourier term counts
- Gradient stroke coloring across frames
- Transparent background GIF output
- Configurable quality, resolution, and duration

## Example Output

Input: SVG path drawing  
Output: Animated GIF showing progressive Fourier reconstruction

Place example SVGs in the `examples/` folder or change configuration to your working folder.

Python 3.9+ recommended.

## Output example

<img src="examples/example.gif" width="60%">


