import numpy as np
from typing import List, Tuple, Dict, Any
import logging

logger = logging.getLogger(__name__)

class VectorUtils:
    @staticmethod
    def normalize_vector(vector: List[float]) -> List[float]:
        """Normalize a vector to unit length"""
        try:
            vec_array = np.array(vector)
            norm = np.linalg.norm(vec_array)
            if norm == 0:
                return vector
            return (vec_array / norm).tolist()
        except Exception as e:
            logger.error(f"Error normalizing vector: {e}")
            return vector
    
    @staticmethod
    def calculate_vector_stats(vectors: List[List[float]]) -> Dict[str, Any]:
        """Calculate statistics for a collection of vectors"""
        try:
            if not vectors:
                return {}
            
            vec_array = np.array(vectors)
            
            return {
                'count': len(vectors),
                'dimensions': len(vectors[0]),
                'mean_magnitude': float(np.mean([np.linalg.norm(v) for v in vec_array])),
                'std_magnitude': float(np.std([np.linalg.norm(v) for v in vec_array])),
                'mean_values': np.mean(vec_array, axis=0).tolist(),
                'std_values': np.std(vec_array, axis=0).tolist()
            }
        except Exception as e:
            logger.error(f"Error calculating vector stats: {e}")
            return {}
    
    @staticmethod
    def find_vector_clusters(
        vectors: List[List[float]], 
        similarity_threshold: float = 0.8
    ) -> List[List[int]]:
        """Find clusters of similar vectors"""
        try:
            if not vectors:
                return []
            
            vec_array = np.array(vectors)
            n_vectors = len(vectors)
            
            # Calculate similarity matrix
            similarity_matrix = np.zeros((n_vectors, n_vectors))
            for i in range(n_vectors):
                for j in range(i, n_vectors):
                    if i == j:
                        similarity_matrix[i][j] = 1.0
                    else:
                        # Cosine similarity
                        dot_product = np.dot(vec_array[i], vec_array[j])
                        norm_i = np.linalg.norm(vec_array[i])
                        norm_j = np.linalg.norm(vec_array[j])
                        
                        if norm_i == 0 or norm_j == 0:
                            similarity = 0.0
                        else:
                            similarity = dot_product / (norm_i * norm_j)
                        
                        similarity_matrix[i][j] = similarity
                        similarity_matrix[j][i] = similarity
            
            # Simple clustering based on similarity threshold
            clusters = []
            visited = set()
            
            for i in range(n_vectors):
                if i in visited:
                    continue
                
                cluster = [i]
                visited.add(i)
                
                for j in range(i + 1, n_vectors):
                    if j not in visited and similarity_matrix[i][j] >= similarity_threshold:
                        cluster.append(j)
                        visited.add(j)
                
                clusters.append(cluster)
            
            return clusters
            
        except Exception as e:
            logger.error(f"Error finding vector clusters: {e}")
            return []
    
    @staticmethod
    def get_vector_diversity_score(vectors: List[List[float]]) -> float:
        """Calculate diversity score for a collection of vectors (0-1, higher = more diverse)"""
        try:
            if len(vectors) < 2:
                return 0.0
            
            vec_array = np.array(vectors)
            n_vectors = len(vectors)
            
            # Calculate average pairwise cosine distance
            total_distance = 0.0
            pair_count = 0
            
            for i in range(n_vectors):
                for j in range(i + 1, n_vectors):
                    # Cosine distance = 1 - cosine similarity
                    dot_product = np.dot(vec_array[i], vec_array[j])
                    norm_i = np.linalg.norm(vec_array[i])
                    norm_j = np.linalg.norm(vec_array[j])
                    
                    if norm_i == 0 or norm_j == 0:
                        distance = 1.0
                    else:
                        similarity = dot_product / (norm_i * norm_j)
                        distance = 1.0 - similarity
                    
                    total_distance += distance
                    pair_count += 1
            
            return total_distance / pair_count if pair_count > 0 else 0.0
            
        except Exception as e:
            logger.error(f"Error calculating vector diversity: {e}")
            return 0.0

# Global vector utils instance
vector_utils = VectorUtils()
