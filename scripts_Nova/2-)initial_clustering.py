

import pycc
from sklearn.cluster import DBSCAN

"""
Objetivo:
        Probar el funcionamiento de diferentes metodos de cluster aplicados a la nube de puntos para detectar ruido global y eliminarlo.

Proceso:
        1-)Carga la nube de puntos seleccionada en CloudCompare
        2-)Aplica clustering (DBSCAN)
        3-)Añade campo escalar a la nube de puntos con id de clusters.

Resultado:
        Proceso muy lento mirar otras alternativas, no se sabe en que clusters quedan incluidos los puntos de ruido
"""


def main():
    cc = pycc.GetInstance() # pycc.ccPythonInstance object
#1-)
#de CloudCompare a numpy ndarray

    entities = cc.getSelectedEntities() #ccPointCloud objects list
    if not entities or len(entities) > 1:
        raise RuntimeError("Please select one point cloud")

    point_cloud = entities[0] #ccPointCloud object
    if not isinstance(point_cloud, pycc.ccPointCloud):
        raise RuntimeError("Selected entity should be a point cloud")

    xyz = point_cloud.points() #Points (x y z) as numpy array

#2-)
#DBSCAN
    d=1 #probar con otros valores
    min_points = 50 #probar con otros valores
    dbscan = DBSCAN (eps=d, min_samples=min_points, n_jobs=-1).fit(xyz)
    clusters = dbscan.labels_ #clusters

#3-)
    #Check names in ScalarField
    scalar_fields: list[str] = []
    for i in range(point_cloud.getNumberOfScalarFields()):
        scalar_fields.append(point_cloud.getScalarFieldName(i))

    #Add ScalarField to PointCloud
    if 'DBSCAN_clusters' not in scalar_fields:
        idx=point_cloud.addScalarField("DBSCAN_clusters", clusters)
    else:
        raise RuntimeError("ScalarField 'DBSCAN_clusters' already exists")

    cc.updateUI()


if __name__=="__main__":
    main()
    print("PROCESO FINALIZADO")