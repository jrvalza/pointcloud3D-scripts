

import pycc
import cccorelib
import numpy as np
from sklearn.neighbors import KDTree
#from utilities import cell_grid, customPCA

"""
Objetivo:
        Filtrar los puntos que son paralelos entre sí
Proceso:
Resultado:

"""

def main():
    cc = pycc.GetInstance() # pycc.ccPythonInstance object
#1-)
    #CloudCompare point cloud to ndarray
    entities = cc.getSelectedEntities() #ccPointCloud objects list
    if not entities or len(entities) > 1:
        raise RuntimeError("Please select one point cloud")

    point_cloud = entities[0] #ccPointCloud object
    if not isinstance(point_cloud, pycc.ccPointCloud):
        raise RuntimeError("Selected entity should be a point cloud")

    xyz_CloudCompare = point_cloud.points() #Original point cloud (x y z) as numpy array not writeable
    sf = point_cloud.getScalarField(point_cloud.getScalarFieldIndexByName('RANSAC_direction')).asArray()
    xyz_CloudCompare = np.append(xyz_CloudCompare, np.expand_dims(sf, axis=1), 1)

    #copy from oribinal point cloud
    xyz = xyz_CloudCompare.copy()
    xyz.flags.writeable = True #ndarray writeable

#2-)
    # Crear KDTree
    slopes = xyz[:, 3]
    tree = KDTree(xyz[:, :2], leaf_size=2)

    parallel_count=0
    for i in range(xyz.shape[0]):
        point = xyz[i]
        neighbors_idx = tree.query_radius(point[:2].reshape(1,-1), r=3)[0]
        near_points = xyz[neighbors_idx]
        x = near_points[:,0]
        y = near_points[:,1]
        z = near_points[:,2]
        direction = near_points[:,3]
        pc = pycc.ccPointCloud(x, y, z)
        pc.addScalarField("direction", direction)
        pc.setCurrentDisplayedScalarField(pc.getScalarFieldIndexByName("direction"))
        cc.addToDB(pc)

if __name__=="__main__":
    main()
    print("PROCESO FINALIZADO ")