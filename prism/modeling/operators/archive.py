"""Registry of instrument calibrations: named FITS files of response matrices.

Package defaults live in ``resources/responses``; user calibrations in
``~/.prism/instruments`` override them. Each registry maps an instrument name
to a file in its directory. Read a calibration with
``Response.from_instrument(name, x, redshift)``; register a new one by saving
a response, ``rsp.save(path)``, then ``add_response_to_archive(name, filename)``.
"""
import os

import yaml

__all__ = ['load_responses_mapping', 'add_response_to_archive', 'list_instruments', 'delete_instrument']


def _get_package_response_dir() -> str:
    """Return the path to the package responses directory."""
    return os.path.join(os.path.dirname(__file__), "..", "..", "..", "resources", "responses")


def _get_user_response_dir() -> str:
    """Return the path to the user's local response directory (~/.prism/instruments/)."""
    return os.path.join(os.path.expanduser("~"), ".prism", "instruments")


def _ensure_user_response_dir() -> str:
    """Ensure user response directory exists and return its path."""
    user_dir = _get_user_response_dir()
    os.makedirs(user_dir, exist_ok=True)
    return user_dir


def _get_user_yaml_path() -> str:
    """Return the path to the user's responses.yaml file."""
    return os.path.join(_get_user_response_dir(), "rsps.yaml")


def _get_package_yaml_path() -> str:
    """Return the path to the package responses.yaml file."""
    return os.path.join(_get_package_response_dir(), "rsps.yaml")


def load_responses_mapping() -> dict:
    """
    Load the combined instrument-to-FITS mapping.
    
    User instruments (~/.prism/instruments/) override package defaults.
    """
    # Load package defaults
    pkg_yaml = _get_package_yaml_path()
    if os.path.exists(pkg_yaml):
        with open(pkg_yaml, "r") as f:
            pkg_mapping = yaml.safe_load(f) or {}
    else:
        pkg_mapping = {}
    
    # Load user instruments (override package)
    user_yaml = _get_user_yaml_path()
    if os.path.exists(user_yaml):
        with open(user_yaml, "r") as f:
            user_mapping = yaml.safe_load(f) or {}
    else:
        user_mapping = {}
    
    # Merge: user overrides package
    combined = {**pkg_mapping, **user_mapping}
    return combined


def _load_user_mapping() -> dict:
    """Load only the user's instrument mapping."""
    user_yaml = _get_user_yaml_path()
    if os.path.exists(user_yaml):
        with open(user_yaml, "r") as f:
            return yaml.safe_load(f) or {}
    return {}


def _save_user_mapping(mapping: dict) -> None:
    """Save the user's instrument mapping."""
    _ensure_user_response_dir()
    user_yaml = _get_user_yaml_path()
    with open(user_yaml, "w") as f:
        yaml.safe_dump(mapping, f)


def add_response_to_archive(inst_name: str, fits_filename: str, clobber: bool = False, user: bool = True) -> None:
    """
    Add or update an instrument-FITS mapping in the archive.
    
    Parameters
    ----------
    inst_name : str
        Name of the instrument
    fits_filename : str
        FITS filename (basename only)
    clobber : bool
        Overwrite existing entry
    user : bool
        If True, save to user directory; if False, save to package directory
    """
    if user:
        mapping = _load_user_mapping()
        if inst_name in mapping and not clobber:
            raise ValueError(f"Instrument '{inst_name}' already in user archive. Use clobber=True to overwrite.")
        mapping[inst_name] = fits_filename
        _save_user_mapping(mapping)
    else:
        # Package directory (for development)
        pkg_yaml = _get_package_yaml_path()
        if os.path.exists(pkg_yaml):
            with open(pkg_yaml, "r") as f:
                mapping = yaml.safe_load(f) or {}
        else:
            mapping = {}
        if inst_name in mapping and not clobber:
            raise ValueError(f"Instrument '{inst_name}' already in package archive. Use clobber=True to overwrite.")
        mapping[inst_name] = fits_filename
        with open(pkg_yaml, "w") as f:
            yaml.safe_dump(mapping, f)


def list_instruments() -> dict:
    """
    List all available instruments with their source (package or user).
    
    Returns
    -------
    dict
        Dictionary with instrument names as keys and 'package' or 'user' as values
    """
    # Load both mappings
    pkg_yaml = _get_package_yaml_path()
    if os.path.exists(pkg_yaml):
        with open(pkg_yaml, "r") as f:
            pkg_mapping = yaml.safe_load(f) or {}
    else:
        pkg_mapping = {}
    
    user_mapping = _load_user_mapping()
    
    result = {}
    for name in pkg_mapping:
        result[name] = 'package'
    for name in user_mapping:
        result[name] = 'user' if name not in pkg_mapping else 'user (override)'
    
    return result


def _calibration_path(instrument):
    """File of a registered instrument; user calibrations override the package."""
    user = _load_user_mapping()
    if instrument in user:
        return os.path.join(_get_user_response_dir(), user[instrument])
    package = _get_package_yaml_path()
    mapping = {}
    if os.path.exists(package):
        with open(package, "r") as f:
            mapping = yaml.safe_load(f) or {}
    if instrument in mapping:
        return os.path.join(_get_package_response_dir(), mapping[instrument])
    raise ValueError(f"Unknown instrument: '{instrument}'. Available: {list(list_instruments())}")


def delete_instrument(instrument_name: str, user_only: bool = True) -> None:
    """
    Remove an instrument from the archive and delete its FITS file.
    
    Parameters
    ----------
    instrument_name : str
        Name of the instrument to delete
    user_only : bool
        If True (default), only search/delete from user directory.
        If False, also check package directory (requires write permissions).
    """
    mapping = _load_user_mapping()
    
    if instrument_name in mapping:
        filename = mapping.pop(instrument_name)
        _save_user_mapping(mapping)
        
        user_dir = _get_user_response_dir()
        fits_path = os.path.join(user_dir, filename)
        if os.path.exists(fits_path):
            os.remove(fits_path)
            print(f"Deleted instrument '{instrument_name}' and file {fits_path}")
        else:
            print(f"Removed instrument '{instrument_name}' from archive (file not found)")
        return

    if not user_only:
        pkg_yaml = _get_package_yaml_path()
        if os.path.exists(pkg_yaml):
            with open(pkg_yaml, "r") as f:
                pkg_mapping = yaml.safe_load(f) or {}
            
            if instrument_name in pkg_mapping:
                filename = pkg_mapping.pop(instrument_name)
                with open(pkg_yaml, "w") as f:
                    yaml.safe_dump(pkg_mapping, f)
                
                pkg_dir = _get_package_response_dir()
                fits_path = os.path.join(pkg_dir, filename)
                if os.path.exists(fits_path):
                    os.remove(fits_path)
                    print(f"Deleted package instrument '{instrument_name}' and file {fits_path}")
                else:
                    print(f"Removed package instrument '{instrument_name}' from archive (file not found)")
                return

    raise ValueError(f"Instrument '{instrument_name}' not found in {'user' if user_only else 'any'} archive.")
