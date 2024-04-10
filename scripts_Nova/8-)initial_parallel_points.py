

import pycc
import cccorelib
import numpy as np
from sklearn.neighbors import KDTree
#from utilities import cell_grid, customPCA

"""
Objetivo:
        Filtrar los puntos que son paralelos entre sí
Proceso:
        1-)Cargamos los datos como ndarray(x,y,z) desde cloudcompare

        2-)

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
        neighbors_idx = tree.query_radius(point[:2].reshape(1,-1), r=3)

        #chequear el numero de vecinos
        if len(neighbors_idx) < 2:
            continue

        for j in neighbors_idx:
            if j != i:
                if np.abs(slopes[i] - slopes[j]) < 0.1:
                    parallel_count += 1
            print('i: ',i ,' j: ', j)
            print(np.abs(slopes[i] - slopes[j]))
            print(parallel_count)
'''
            #x = split[:,0]
            #y = split[:,1]
            #z = split[:,2]
            #direction = split[:,3]
            #pc = pycc.ccPointCloud(x, y, z)
            #pc.addScalarField("direction", direction)
            #pc.setCurrentDisplayedScalarField(pc.getScalarFieldIndexByName("direction"))
            #cc.addToDB(pc)

#3-)

    #cc.addToDB()

'''
if __name__=="__main__":
    main()
    print("PROCESO FINALIZADO ")