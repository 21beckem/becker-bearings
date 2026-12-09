import importlib.util
from importlib.metadata import PackageNotFoundError, version
import subprocess
import sys

# Map 'import_name': 'pip-package-name'
REQUIRED_PACKAGES = {
    'numpy': 'numpy',
    'cv2': 'opencv-python',
    'PIL': 'pillow',
    'torch': 'torch',
    'transformers': 'transformers',
    'serial': 'pyserial',
    'matplotlib': 'matplotlib',
    'open3d': 'open3d',
    'scipy': 'scipy',
    'skimage': 'scikit-image',
    'pyqtgraph': 'pyqtgraph',
    'OpenGL': 'PyOpenGL',
    'PySide6': 'PySide6',
    'pyttsx3': 'pyttsx3',
    'qrcode': 'qrcode',
    'onnxruntime': 'onnxruntime',
    'google.genai': 'google-genai>=3.2.0',
}

if (sys.platform.startswith('win')):
    REQUIRED_PACKAGES['_curses'] = 'windows-curses'

def is_available(import_name):
    try:
        if importlib.util.find_spec(import_name) is None:
            return False
        if import_name == 'google.genai':
            major, minor = (
                int(part) for part in version('google-genai').split('.')[:2]
            )
            return (major, minor) >= (3, 2)
        return True
    except (ImportError, ModuleNotFoundError, PackageNotFoundError, ValueError):
        # Looking up a dotted module raises when its namespace package is not
        # installed at all (for example google.genai on a fresh environment).
        return False


missing = [pip_name for import_name, pip_name in REQUIRED_PACKAGES.items()
           if not is_available(import_name)]

if missing:
    print(f'Installing missing packages: {', '.join(missing)}')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', *missing])
else:
    print('All required packages are already installed.')
