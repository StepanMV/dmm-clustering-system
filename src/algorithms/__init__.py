"""
ClusteringMethods Package - UPDATED with VP-Tree Bregman (БЕЗ pyBregman)

Автоматическая загрузка всех алгоритмов кластеризации
"""

# Импорт базовых классов и алгоритмов
from src.algorithms.strategies import *

# Импорт WaveClustering
try:
    from src.algorithms.wave import (
        ConcreteStrategyWaveClustering,
        WaveClustering
    )
    print("✅ WaveClustering успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ WaveClustering не загружен: {e}")
    print("   Убедитесь, что установлены: pip install PyWavelets scipy")

# Импорт BallTree Clustering
try:
    from src.algorithms.ball_tree import (
        ConcreteStrategyBallTree,
        BallTreeClustering
    )
    print("✅ BallTree Clustering успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ BallTree Clustering не загружен: {e}")
    print("   Убедитесь, что установлены: pip install scikit-learn scipy numpy")

# ============================================================================
# Импорт VP-Tree Bregman Clustering (БЕЗ pyBregman!)
# ============================================================================
try:
    from src.algorithms.vp_tree import (
        ConcreteStrategyVPTreeBregman,
        VPTreeBregmanClustering
    )
    print("✅ VP-Tree Bregman Clustering успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ VP-Tree Bregman Clustering не загружен: {e}")
    print("   Убедитесь, что установлены: pip install scipy scikit-learn numpy")

try:
    from src.algorithms.hp_stream import (
        ConcreteStrategyHPStream,
        HPStreamClustering
    )
    print("✅ HPStreamClustering успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  HPStreamClustering не загружен: {e}")
    print("   Убедитесь, что установлены: pip install numpy scikit-learn")

# Импорт KMeans с PCA
try:
    from src.algorithms.k_means import (
        ConcreteStrategyKMeans_from_SKLEARN
    )
    print("✅ KMeans (SKLearn) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  KMeans (SKLearn) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install scikit-learn numpy")

# Импорт MiniBatchKMeans
try:
    from src.algorithms.mini_batch_k_means import (
        ConcreteStrategyMiniBatchKMeans_from_SKLEARN
    )
    print("✅ MiniBatchKMeans (SKLearn) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  MiniBatchKMeans (SKLearn) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install scikit-learn numpy")

# Импорт AgglomerativeClustering
try:
    from src.algorithms.agglomerative import (
        ConcreteStrategyAgglomerative_from_SKLEARN
    )
    print("✅ AgglomerativeClustering (SKLearn) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  AgglomerativeClustering (SKLearn) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install scikit-learn numpy")

# Импорт MeanShift
try:
    from src.algorithms.mean_shift import (
        ConcreteStrategyMeanShift_from_SKLEARN
    )
    print("✅ MeanShift (SKLearn) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  MeanShift (SKLearn) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install scikit-learn numpy")

# Импорт K-Medians
try:
    from src.algorithms.k_medians import (
        ConcreteStrategyKMedians_from_PYCLUSTERING
    )
    print("✅ K-Medians (PyClustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  K-Medians (PyClustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering scikit-learn numpy")

# Импорт X-Means
try:
    from src.algorithms.x_means import (
        ConcreteStrategyXMeans_from_PYCLUSTERING
    )
    print("✅ X-Means (PyClustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  X-Means (PyClustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering scikit-learn numpy")

# Импорт MBSAS
try:
    from src.algorithms.mbsas import (
        ConcreteStrategyMBSAS_from_PYCLUSTERING
    )
    print("✅ MBSAS (PyClustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  MBSAS (PyClustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering scikit-learn numpy")

# Импорт SOM
try:
    from src.algorithms.som import (
        ConcreteStrategySOM_from_PYCLUSTERING
    )
    print("✅ SOM (PyClustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  SOM (PyClustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering scikit-learn numpy")

# Импорт CLIQUE
try:
    from src.algorithms.clique import (
        ConcreteStrategyCLIQUE
    )
    print("✅ CLIQUE (pyclustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  CLIQUE (pyclustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering numpy")

# Импорт CLARANS
try:
    from src.algorithms.clarans import (
        ConcreteStrategyCLARANS
    )
    print("✅ CLARANS (pyclustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️  CLARANS (pyclustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering numpy")

# Импорт DENCLUE
try:
    from src.algorithms.denclue import DENCLUE, ConcreteStrategyDENCLUE
    print("✅ DENCLUE успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ DENCLUE не загружен: {e}")
    print("   Убедитесь, что установлены: pip install numpy scipy scikit-learn")

# Импорт расширенного FCM (существующий fuzzy_cmeans сохраняется)
try:
    from src.algorithms.fcm import ConcreteStrategyFCM_from_PYCLUSTERING
    print("✅ FCM (PyClustering) успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ FCM (PyClustering) не загружен: {e}")
    print("   Убедитесь, что установлены: pip install pyclustering scikit-learn numpy")

# Импорт DenStream
try:
    from src.algorithms.den_stream import (
        ConcreteStrategyDENSTREAM,
        DenStreamClustering
    )
    print("✅ DenStreamClustering успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ DenClustering не загружен: {e}")
    print("   Убедитесь, что установлены: pip install denstream")

# Импорт PROCLUS
try:
    from src.algorithms.proclus import PROCLUS, ConcreteStrategyPROCLUS
    print("✅ PROCLUS успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ PROCLUS не загружен: {e}")
    print("   Убедитесь, что установлены: pip install numpy scikit-learn")

# Импорт PreDeCon
try:
    from src.algorithms.pre_de_con import (
        ConcreteStrategyPreDeCon,
        PreDeConClustering,
    )
    print("✅ PreDeCon успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ PreDeCon не загружен: {e}")
    print("   Убедитесь, что установлены: pip install predecon-exioreed==0.1.1")

# Импорт Robust Single-Linkage
try:
    from ClusteringMethods.RobustSingleLinkageClustering import (
        ConcreteStrategyRobustSingleLinkage,
    )
    print("✅ Robust Single-Linkage успешно загружен и зарегистрирован!")
except ImportError as e:
    print(f"⚠️ Robust Single-Linkage не загружен: {e}")
    print(" Убедитесь, что установлены: pip install scipy scikit-learn")

# Экспортируем все
__all__ = [
    'Strategy',
    'StrategiesManager',
    'Context',
    'ConcreteStrategyWaveClustering',
    'WaveClustering',
    'ConcreteStrategyBallTree',
    'BallTreeClustering',
    'ConcreteStrategyVPTreeBregman',
    'VPTreeBregmanClustering',
    'ConcreteStrategyHPStream',
    'HPStreamClustering',
    'ConcreteStrategyKMeans_from_SKLEARN',
    'ConcreteStrategyMiniBatchKMeans_from_SKLEARN',
    'ConcreteStrategyAgglomerative_from_SKLEARN',
    'ConcreteStrategyMeanShift_from_SKLEARN',
    'ConcreteStrategyKMedians_from_PYCLUSTERING',
    'ConcreteStrategyXMeans_from_PYCLUSTERING',
    'ConcreteStrategyMBSAS_from_PYCLUSTERING',
    'ConcreteStrategySOM_from_PYCLUSTERING',
    'ConcreteStrategyCLIQUE',
    'ConcreteStrategyCLARANS',
    'DENCLUE',
    'ConcreteStrategyDENCLUE',
    'ConcreteStrategyFCM_from_PYCLUSTERING',
    'DenStreamClustering',
    'ConcreteStrategyDENSTREAM',
    'PROCLUS',
    'ConcreteStrategyPROCLUS',
    'PreDeConClustering',
    'ConcreteStrategyPreDeCon',
    'ConcreteStrategyRobustSingleLinkage',
]
