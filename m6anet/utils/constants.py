r"""
This module is a collection of builder functions used during training and inference for building Python object from configuration files
Supports multiple RNA modification types including m6A, m5C, and others
"""
import pkg_resources
from itertools import product
import numpy as np
from typing import Dict, List, Tuple

DEFAULT_PRETRAINED_MODELS = ['HCT116_RNA002', 'arabidopsis_RNA002', 'HEK293T_RNA004']

DEFAULT_PRETRAINED_MODEL = 'HCT116_RNA002'
DEFAULT_MODEL_CONFIG = pkg_resources.resource_filename('m6anet.model', 'configs/model_configs/m6anet.toml')
DEFAULT_MODEL_WEIGHTS = pkg_resources.resource_filename('m6anet.model', 'model_states/rna002_hct116.pt')
DEFAULT_NORM_PATH = pkg_resources.resource_filename('m6anet.model', 'norm_factors/rna002_hct116.joblib')
DEFAULT_MIN_READS = 20
DEFAULT_READ_THRESHOLD = 0.033379376

ARABIDOPSIS_MODEL_WEIGHTS = pkg_resources.resource_filename('m6anet.model', 'model_states/rna002_arabidopsis_virc.pt')
ARABIDOPSIS_NORM_PATH = pkg_resources.resource_filename('m6anet.model', 'norm_factors/rna002_arabidopsis_virc.joblib')
ARABIDOPSIS_READ_THRESHOLD = 0.0032978046219796

HEK293TRNA004_GLORI_MODEL_WEIGHTS = pkg_resources.resource_filename('m6anet.model', 'model_states/rna004_hek293t_glori.pt')
HEK293TRNA004_M6ACE_MODEL_WEIGHTS = pkg_resources.resource_filename('m6anet.model', 'model_states/rna004_hek293t_m6ace.pt')

PRETRAINED_CONFIGS = {'HCT116_RNA002': (DEFAULT_MODEL_WEIGHTS, DEFAULT_READ_THRESHOLD, DEFAULT_NORM_PATH),
                      'arabidopsis_RNA002': (ARABIDOPSIS_MODEL_WEIGHTS, ARABIDOPSIS_READ_THRESHOLD, ARABIDOPSIS_NORM_PATH),
                      'HEK293T_RNA004': (HEK293TRNA004_GLORI_MODEL_WEIGHTS, DEFAULT_READ_THRESHOLD, DEFAULT_NORM_PATH),
                      'HEK293T_RNA004_M6ACE': (HEK293TRNA004_M6ACE_MODEL_WEIGHTS, DEFAULT_READ_THRESHOLD, DEFAULT_NORM_PATH)}

NUM_NEIGHBORING_FEATURES = 1

# Define modification types and their motifs
# m6A: DRACH motif (D=A/G/T, R=A/G, A=m6A, C=C, H=A/C/T)
# m5C: RCGGY motif (R=A/G, C=m5C, G=G, G=G, Y=C/T)
# Ψ (pseudouridine): Various motifs depending on context
# m1A: Various motifs

MODIFICATION_TYPES = {
    'm6A': {
        'center_motifs': [['A', 'G', 'T'], ['G', 'A'], ['A'], ['C'], ['A', 'C', 'T']],
        'description': 'N6-methyladenosine',
        'default_threshold': DEFAULT_READ_THRESHOLD,
        'model_weights': DEFAULT_MODEL_WEIGHTS,
        'norm_path': DEFAULT_NORM_PATH
    },
    'm5C': {
        'center_motifs': [['A', 'G'], ['C'], ['G'], ['G'], ['C', 'T']],
        'description': '5-methylcytosine',
        'default_threshold': 0.05,  # Default threshold for m5C (to be tuned)
        'model_weights': None,  # To be provided by user
        'norm_path': DEFAULT_NORM_PATH
    },
    'Psi': {
        'center_motifs': [['U', 'C'], ['U'], ['U'], ['A', 'G'], ['A', 'U', 'C']],
        'description': 'Pseudouridine',
        'default_threshold': 0.05,
        'model_weights': None,
        'norm_path': DEFAULT_NORM_PATH
    },
    'm1A': {
        'center_motifs': [['A', 'G'], ['A'], ['A'], ['C', 'U'], ['A', 'C', 'U']],
        'description': 'N1-methyladenosine',
        'default_threshold': 0.05,
        'model_weights': None,
        'norm_path': DEFAULT_NORM_PATH
    }
}

def get_modification_type(mod_type: str = 'm6A') -> Dict:
    """
    Get configuration for a specific modification type
    
    Args:
        mod_type: Modification type string (e.g., 'm6A', 'm5C', 'Psi', 'm1A')
    
    Returns:
        Dictionary containing modification configuration
    """
    if mod_type not in MODIFICATION_TYPES:
        raise ValueError(f"Unknown modification type '{mod_type}'. "
                        f"Available types: {list(MODIFICATION_TYPES.keys())}")
    return MODIFICATION_TYPES[mod_type]

def get_center_motifs(mod_type: str = 'm6A') -> List[List[str]]:
    """
    Get center motifs for a specific modification type
    
    Args:
        mod_type: Modification type string
    
    Returns:
        List of lists containing nucleotide options for each position
    """
    return get_modification_type(mod_type)['center_motifs']

def get_all_kmers_for_mod(mod_type: str = 'm6A', num_neighbors: int = NUM_NEIGHBORING_FEATURES) -> Tuple[np.ndarray, Dict, Dict, List[str]]:
    """
    Generate all possible k-mers for a specific modification type
    
    Args:
        mod_type: Modification type string
        num_neighbors: Number of neighboring features to consider
    
    Returns:
        Tuple containing:
            - ALL_KMERS: numpy array of all unique 5-mers
            - KMER_TO_INT: dictionary mapping k-mer to integer
            - INT_TO_KMER: dictionary mapping integer to k-mer
            - MOD_KMERS: list of center motif k-mers for the modification type
    """
    center_motifs = get_center_motifs(mod_type)
    flanking_motifs = [['G', 'A', 'C', 'T'] for i in range(num_neighbors)]
    all_kmers = list(["".join(x) for x in product(*(flanking_motifs + center_motifs + flanking_motifs))])
    all_kmers = np.unique(np.array(list(map(lambda x: [x[i:i+5] for i in range(len(x) -4)],
                                        all_kmers))).flatten())
    kmer_to_int = {all_kmers[i]: i for i in range(len(all_kmers))}
    int_to_kmer = {i: all_kmers[i] for i in range(len(all_kmers))}
    mod_kmers = ["".join(x) for x in product(*center_motifs)]
    
    return all_kmers, kmer_to_int, int_to_kmer, mod_kmers

# Default m6A configuration (backward compatibility)
CENTER_MOTIFS = MODIFICATION_TYPES['m6A']['center_motifs']
FLANKING_MOTIFS = [['G', 'A', 'C', 'T'] for i in range(NUM_NEIGHBORING_FEATURES)]
ALL_KMERS, KMER_TO_INT, INT_TO_KMER, M6A_KMERS = get_all_kmers_for_mod('m6A')
