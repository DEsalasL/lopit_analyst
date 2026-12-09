import threading
import gc
try:
    import GPUtil
except ImportError:
    GPUtil = None

"""
GPU memory management and RAPIDS RMM initialization for LOPIT workflows.

This module manages GPU resources for RAPIDS cuML/cuDF operations including:
- Thread-safe RMM (RAPIDS Memory Manager) initialization
- GPU availability detection and validation
- Memory pool configuration and cleanup
- GPU information querying

Key Features:
- Single initialization per process (prevents multiple init errors)
- Thread-safe initialization via locking
- Configurable memory pool sizes (initial: 2GB, max: 20GB)
- Automatic fallback if GPU unavailable
- Memory cleanup between operations (CuPy memory pools)
- GPU utilization monitoring

Global State Variables:
    _rmm_initialized (bool): Whether RMM has been initialized
    _rmm_lock (threading.Lock): Thread lock for initialization
    _gpu_available (bool): Whether GPU is available and initialized

Usage Pattern:
    1. Call initialize_rmm_once() at process start
    2. Check _gpu_available before GPU operations
    3. Call cleanup_gpu_memory() between datasets
    4. All GPU-safe functions check _gpu_available first

Dependencies:
    - rmm: RAPIDS Memory Manager
    - cudf: GPU DataFrames
    - cuml: GPU machine learning
    - cupy: GPU arrays
    - GPUtil (optional): GPU monitoring
"""

# Global variables for RMM management
_rmm_initialized = False
_rmm_lock = threading.Lock()
_gpu_available = False


def get_gpu_info_simple():
    """
    Query and format basic GPU information for all available GPUs.

    Retrieves GPU properties including memory usage and utilization using
    GPUtil. Provides simplified, human-readable GPU status.

    Returns:
        list or None: List of GPU info dictionaries, one per GPU:
            [{
                'GPU ID': int,
                'Name': str,
                'Total memory (mb)': float,
                'Used memory (mb)': float,
                'Free memory (mb)': float,
                'GPU load': float # 0-100%
            }, ...]
            Returns None if GPUtil is not installed or an error occurs

    Notes:
        - GPU load represents compute utilization (0-100%)
        - Memory values in megabytes
        - Returns None if GPUtil is missing or an exception occurs
    """

    if GPUtil is None:
        return None

    try:
        gpus = GPUtil.getGPUs()
        gpu_info = []

        for gpu in gpus:
            gpu_data = {
                'GPU ID': gpu.id,
                'Name': gpu.name,
                'Total memory (mb)': gpu.memoryTotal,
                'Used memory (mb)': gpu.memoryUsed,
                'Free memory (mb)': gpu.memoryFree,
                'GPU load': gpu.load * 100  # Convert to percentage
            }
            gpu_info.append(gpu_data)

        return gpu_info

    except Exception as e:
        print(f"Error getting GPU info: {e}")
        return None


def initialize_rmm_once() -> bool:
    """
    Initialize RAPIDS Memory Manager (RMM) with a thread-safe singleton pattern.

    Ensures RMM is initialized exactly once per process, even with concurrent
    calls. Configures memory pools for optimal GPU performance in LOPIT workflows.
    Sets a global _gpu_available flag for other functions to check.

    Thread Safety:
        Uses threading.Lock to ensure only one thread initializes RMM.
        Subsequent calls return cached initialization status.

    RMM Configuration:
        - pool_allocator: True (reduces allocation overhead)
        - managed_memory: False (better for single GPU, less overhead)
        - initial_pool_size: "2GB" (conservative startup allocation)
        - maximum_pool_size: "20GB" (leaves room for OS and other processes)

    Returns:
        bool: True if GPU is available and RMM initialized successfully,
              False if initialization failed or GPU is unavailable
        - Sets global _rmm_initialized to True (prevents re-initialization)
        - Sets global _gpu_available based on success/failure
        - Prints GPU info on successful initialization
        - Prints an error message on failure
        - Imports RAPIDS libraries (rmm, cudf, cuml)

    Notes:
        - Safe to call multiple times (idempotent after first call)
        - Failed initialization sets _rmm_initialized=True to prevent retries
        - All GPU operations should check _gpu_available before proceeding
        - Memory pool sizes chosen for typical proteomics datasets
        - Adjust pool sizes if working with very large datasets (>10GB)

    """

    global _rmm_initialized, _gpu_available
    
    with _rmm_lock:
        if _rmm_initialized:
            return _gpu_available
            
        try:
            import rmm
            import cudf
            from cuml.decomposition import TruncatedSVD
            from cuml.manifold import TSNE
            from cuml import UMAP
            from cuml.preprocessing import StandardScaler as cuStandardScaler
            
            # Initialize RMM with optimized settings
            rmm.reinitialize(
                pool_allocator=True,
                managed_memory=False,  # Better for single GPU
                initial_pool_size="2GB",  # Conservative start
                maximum_pool_size="20GB"  # Leave room for other processes
            )
            
            _rmm_initialized = True
            _gpu_available = True
            gpu_info = get_gpu_info_simple()
            print(f"\nRMM successfully  initialized for {gpu_info}\n")
            return True
            
        except Exception as e:
            print(f"Failed to initialize RMM: {e}")
            _rmm_initialized = True  # Don't try again
            _gpu_available = False
            return False

def cleanup_gpu_memory():
    """
    Free GPU memory by clearing CuPy memory pools and forcing garbage collection.

    Reclaims GPU memory between operations to prevent memory accumulation and
    out-of-memory errors. Essential for processing multiple datasets sequentially.

    Cleanup Operations:
        1. Force Python garbage collection (gc.collect())
        2. Free all CuPy default memory pool blocks
        3. Free all CuPy pinned memory pool blocks

    Returns:
        None

    Side Effects:
        - Prints "GPU memory cleaned" on success
        - Silently passes if GPU libraries not available or cleanup fails
        - Triggers garbage collection (may cause brief pause)
        - Frees GPU memory (visible via nvidia-smi)

    Notes:
        - Safe to call even if GPU not initialized (silently passes)
        - Should be called between large operations (t-SNE, UMAP, PCA)
        - Does NOT reset RMM pool allocator
        - Memory freed is returned to GPU memory pool, not released to OS
        - Particularly important when processing multiple datasets

    Best Practices:
        - Call after each major GPU operation
        - Call at end of each dataset processing loop
        - Not needed between small operations (adds overhead)
        - Monitor GPU memory usage with nvidia-smi to optimize placement

    CuPy Memory Pools:
        - Default pool: Standard GPU memory allocations
        - Pinned pool: Page-locked host memory for faster transfers
        - free_all_blocks(): Returns memory to GPU, doesn't shrink pool
    """
    
    try:
        import cudf
        import cupy as cp
        # Force garbage collection
        gc.collect()
        # Clear CuPy memory pool
        cp.get_default_memory_pool().free_all_blocks()
        cp.get_default_pinned_memory_pool().free_all_blocks()
        print("GPU memory cleaned")
    except:
        pass
