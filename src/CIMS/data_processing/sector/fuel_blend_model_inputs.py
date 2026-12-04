"""Regional blend nodes by fuel market (IA26): runs model/fuel_blend.py in the model-inputs step."""
import sys

from CIMS.data_processing.model.fuel_blend import main

if __name__ == '__main__':
    sys.exit(main())
