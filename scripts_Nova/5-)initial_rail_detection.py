

import pycc
import cccorelib
import numpy as np
import dendromatics as dm
from scipy.stats import scoreatpercentile

"""
Objetivo:
        Obtener los puntos que hacen parte de cada carril de via
Proceso:
        1-)Cargamos los datos como ndarray(x,y,z) desde cloudcompare

        2-)Obtenemos un mallado de tamaño 'cell_size' en todo el conjunto de datos

        3-)Filtramos los puntos acorde a varias condiciones

Resultado:
        Se consigue filtrar los puntos que pertencen a las vias, pero sigue existiendo ruido
        Debe mejorarse el filtrado de puntos por celda
        Se continua con PCA o RANSAC para filtrar por direccion

"""

#Obtención de grid
def cell_grid(cloud, cell_size):
    #Init
    x = cloud[:,0]
    y = cloud[:,1]

    # número de celdas en x e y
    n_cell_x = int(np.ceil((x.max() - x.min()) / cell_size))
    n_cell_y = int(np.ceil((y.max() - y.min()) / cell_size))

    # límites de las celdas
    cell_x = np.linspace(x.min(), x.max(), n_cell_x + 1)
    cell_y = np.linspace(y.min(), y.max(), n_cell_y + 1)

    # array para almacenar los puntos que definen cada celda
    cells= np.empty((n_cell_x * n_cell_y, 4, 2))
    count=0
    for i in range(n_cell_x):
        for j in range(n_cell_y):
            x_min = cell_x[i]
            x_max = cell_x[i + 1]
            y_min = cell_y[j]
            y_max = cell_y[j + 1]
            cell_points = np.array([[x_min, y_min],
                                    [x_max, y_min],
                                    [x_max, y_max],
                                    [x_min, y_max]
                                    ])
            cells[count] = cell_points
            count+=1
    return cells





def merge(clouds, name_merge='merge_cloud'):
    total_num_points = sum(cloud.size() for cloud in clouds)

    merge_result = pycc.ccPointCloud(name_merge)
    merge_result.reserve(total_num_points)

    for cloud_idx, cloud in enumerate(clouds):
        for point_idx in range(cloud.size()):
            merge_result.addPoint(cloud.getPoint(point_idx))

    pos = 0
    for cloud in clouds:
        for i in range(cloud.getNumberOfScalarFields()):
            scalarFieldName = cloud.getScalarFieldName(i)
            idx = merge_result.getScalarFieldIndexByName(scalarFieldName)

            if idx == -1:
                idx = merge_result.addScalarField(scalarFieldName)
                if idx == -1:
                    raise RuntimeError("Failed to add ScalarField")

            scalarField = cloud.getScalarField(i)
            sf = merge_result.getScalarField(idx)
            sf.asArray()[pos: pos + scalarField.size()] = scalarField.asArray()[:]
            sf.computeMinAndMax()

        pos += cloud.size()

    return merge_result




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

    #copy from oribinal point cloud
    xyz = xyz_CloudCompare.copy()
    xyz.flags.writeable = True #ndarray writeable

#2-)
    #Voxelizacion
    #tamaño de voxel
    #res=0.1
    #xyz, vox_to_cloud_ind, cloud_to_vox_ind = dm.voxelate(cloud=xyz, resolution_xy=res, resolution_z=res, with_n_points=False)

    cells = cell_grid(xyz, cell_size=1) # con cell_size= 1 funciona bastante bien, aunque tarda más

    #====================================================
    #Para visualizar las celdas en CloudCompare
    #====================================================
    grid = pycc.ccPointCloud()
    for cell in cells:
        for point in cell:
            grid.addPoint(cccorelib.CCVector3(point[0], point[1], 0))
    grid.setName("Mallado")
    cc.addToDB(grid)

    #====================================================
    #====================================================


#3-)
    #Iterando por celda
    clouds = []
    for cell in cells:

        # Limites de cada celda
        x_min, y_min = cell[0]
        x_max, y_max = cell[2]

        # filtrando los puntos que estan contenidos en cada celda
        mask = np.where((xyz[:,0] >= x_min) & (xyz[:,0] <= x_max) & (xyz[:,1] >= y_min) & (xyz[:,1] <= y_max))
        cell_points = xyz[mask]

        #Trabajamos con celdas que tengan mas de 20 puntos (esto puede cambiarse)
        if cell_points.shape[0] > 20:

            #Percentil 10% de altura en cada celda
            mdt = scoreatpercentile(cell_points[:, 2], 10)

            ##Condicion 1
            #Verificacion de que menos del 10% de puntos se situen entre mdt+0.5 y mdt+4.5
            mask_1 = np.where((cell_points[:, 2] >= mdt+0.5) & (cell_points[:, 2] <= mdt+4.5))
            condition1 = (cell_points[mask_1].shape[0] / cell_points.shape[0])*100 #Porcentaje de puntos entre [mdt+0.5 , mdt+4.5]

            if condition1 < 10.0:
                #En las celdas que cumplen la condicion, se filtran los puntos del terreno (z < mdt+0.5)
                mask_2 = np.where((cell_points[:, 2] < mdt+0.5))
                ground_points = cell_points[mask_2]

                #====================================================
                #Para visualizar la nube de punto de terreno por celda
                #====================================================
                cell_groundpoint = pycc.ccPointCloud(ground_points[:,0], ground_points[:,1], ground_points[:,2])
                cell_groundpoint.addScalarField("Z", ground_points[:,2])
                cell_groundpoint.setName("Puntos ground por celda")
                cell_groundpoint.setCurrentDisplayedScalarField(cell_groundpoint.getScalarFieldIndexByName("Z"))
                cc.addToDB(cell_groundpoint)
                #====================================================
                #====================================================

            ##Condicion 2
                #Percentiles de altura
                p10 = scoreatpercentile(ground_points[:, 2], 10)
                p98 = scoreatpercentile(ground_points[:, 2], 98)
                condition2 = p98-p10

                #Si la diferencia de percentiles es mayor a 10cm, los ground_points se filtran para obtener los puntos
                #que estan entre (p98-0.10 , p98)
                if condition2 > 0.10:
                    mask_3 = np.where((ground_points[:, 2] > p98-0.10) & (ground_points[:, 2] < p98))
                    track_points = ground_points[mask_3]

            ##Condicion 3
                    #Si los puntos que estan entre (p98-0.10 , p98) son menos del 50% respecto a los ground_points,
                    #estos puntos son potencialemnte puntos de riel
                    condition3 = (track_points.shape[0] / ground_points.shape[0])*100
                    if condition3 < 50:

                        point_cloud_track = pycc.ccPointCloud(track_points[:,0], track_points[:,1], track_points[:,2])
                        point_cloud_track.addScalarField("ZCoord", track_points[:,2])
                        #clouds.append(point_cloud_track)
                        point_cloud_track.setCurrentDisplayedScalarField(point_cloud_track.getScalarFieldIndexByName("ZCoord"))
                        cc.addToDB(point_cloud_track)

#    merged_cloud = merge(clouds, name_merge='Track_points')
#    merged_cloud.setCurrentDisplayedScalarField(merged_cloud.getScalarFieldIndexByName("ZCoord"))
#    cc.addToDB(merged_cloud)

if __name__=="__main__":
    main()
    print("PROCESO FINALIZADO")