"""Lossless FITS storage for fixed responses.

This Prism format stores a CSR matrix and explicit coordinate grids. Matrix
entries act on sampled values; no probability normalization is implied.
"""
from pathlib import Path
import hashlib
import os
import tempfile
import json
import numpy as np
from scipy.sparse import csr_matrix
from astropy.io import fits


def _atomic_write(hdus, filename, overwrite=False):
    target = Path(filename)
    if target.exists() and not overwrite:
        raise FileExistsError(f'File exists: {target}')
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=''.join(target.suffixes) or '.fits', delete=False) as stream:
        stage = Path(stream.name)
    try:
        fits.HDUList(hdus).writeto(stage, overwrite=True, checksum=True)
        os.replace(stage, target)
    finally:
        stage.unlink(missing_ok=True)


def _operator_state(operator):
    from .response import Response
    if not isinstance(operator, Response):
        raise ValueError('Only a Response can be stored as a matrix; other operators require an explicit reconstruction rule.')
    return dict(kind='response', name=operator.name)


def _check_persistable(operator):
    """Responses are stored as matrices; other operators need a saved recipe."""
    from .convolution import _FourierConvolution
    from .native import _Operator
    from .response import Response
    from ..astro.kinematics import _Shift
    if isinstance(operator, _Operator) and not isinstance(operator, (Response, _FourierConvolution, _Shift)):
        raise ValueError(f'{type(operator).__name__} has no explicit reconstruction rule and cannot be saved.')


def _legacy_state(recipe):
    """Fingerprint state of a session saved by SpectralResponse (before Response)."""
    return dict(kind='spectral', flexible=bool(recipe.get('flexible', True)),
                z=float(recipe.get('redshift', recipe.get('z', 0.))),
                renormalize=bool(recipe.get('renormalize', False)))


def _operator_digest(operator, state=None):
    """Fingerprint coefficients and grids.

    ``state`` is the stored state of a legacy file, whose fingerprint also
    covered the evaluation options of the former operator classes.
    """
    state = dict(_operator_state(operator) if state is None else state)
    state.pop('name', None)
    digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode())
    matrix = csr_matrix(operator.matrix)
    digest.update(np.asarray(matrix.shape, dtype='<i8').tobytes())
    for array in [matrix.data, matrix.indices, matrix.indptr]:
        dtype = '<f8' if array.dtype.kind == 'f' else '<i8'
        digest.update(np.asarray(array, dtype=dtype).tobytes())
    for grid in [operator.x, operator.xout]:
        digest.update(b'')   # legacy unit marker: numeric grids
        digest.update(np.asarray(grid, dtype='<f8').tobytes())
    return digest.hexdigest()


def _load_operator(filename):
    """Response and fingerprint of a saved operator file, legacy kinds included."""
    from .response import Response
    matrix, x, xout, state = _read_operator(filename)
    if state.get('renormalize'):
        raise ValueError('Renormalized legacy responses are no longer supported; rebuild the response.')
    operator = Response(matrix, x, xout, name=state.get('name', 'rsp'))
    return operator, _operator_digest(operator, state)


def _write_operator(operator, filename, overwrite=False):
    state = _operator_state(operator)
    matrix = csr_matrix(operator.matrix)
    if matrix.dtype.kind not in 'fiu' or not np.all(np.isfinite(matrix.data)):
        raise ValueError('Operator coefficients must be finite real numbers.')
    header = fits.Header()
    header['FORMAT'] = 'PRISMLIN'
    header['VERSION'] = 1
    header['NINPUT'] = matrix.shape[1]
    header['NOUTPUT'] = matrix.shape[0]
    header['ACTION'] = 'SAMPLES'
    header['STATE'] = json.dumps(state, sort_keys=True)
    hdus = [fits.PrimaryHDU(header=header),
            fits.ImageHDU(matrix.data, name='DATA'),
            fits.ImageHDU(matrix.indices.astype(np.int64), name='INDICES'),
            fits.ImageHDU(matrix.indptr.astype(np.int64), name='INDPTR')]
    same = np.array_equal(operator.x, operator.xout)
    hdus[0].header['SAMEGRID'] = same
    for name, grid in [('X', operator.x), ('XOUT', None if same else operator.xout)]:
        if grid is not None:
            hdus.append(fits.ImageHDU(np.asarray(grid), name=name))
    _atomic_write(hdus, filename, overwrite)


def _read_operator(filename):
    """Matrix, numeric grids and stored state; units of legacy grids are dropped."""
    with fits.open(filename) as hdus:
        header = hdus[0].header
        if header.get('FORMAT') != 'PRISMLIN' or header.get('VERSION') != 1 or header.get('ACTION') != 'SAMPLES':
            raise ValueError('Unsupported discretized-operator FITS format or version.')
        for hdu in hdus:
            if hdu.verify_checksum() != 1 or hdu.verify_datasum() != 1:
                raise ValueError('Operator FITS checksum is missing or invalid.')
        shape = (header['NOUTPUT'], header['NINPUT'])
        data = np.asarray(hdus['DATA'].data)
        data = data.astype(data.dtype.newbyteorder('='), copy=True)
        indices = np.array(hdus['INDICES'].data, dtype=np.int64)
        indptr = np.array(hdus['INDPTR'].data, dtype=np.int64)
        matrix = csr_matrix((data, indices, indptr), shape=shape)
        matrix.check_format(full_check=True)
        def grid(name):
            if name not in hdus:
                return None
            return np.array(hdus[name].data, dtype=float)
        x = grid('X')
        xout = x if header['SAMEGRID'] else grid('XOUT')
        state = json.loads(header['STATE'])
    if x is None:
        raise ValueError('The operator file has no model grid.')
    return matrix, x, (x if xout is None else xout), state
