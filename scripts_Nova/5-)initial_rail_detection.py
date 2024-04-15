

import pycc
import numba
import cccorelib
import numpy as np
import dendromatics as dm
from sklearn.linear_model import RANSACRegressor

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
@numba.jit
def makeGrid(cloud, cell_size):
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


def custom_ransac(cloud):
    # Extraer las coordenadas x, y, z
    x = cloud[:, 0]
    y = cloud[:, 1]
    z = cloud[:, 2]
    # Aplicar la regresión RANSAC
    model_ransac = RANSACRegressor(min_samples=2,
                                    max_trials=100,
                                    loss='absolute_error',
                                    residual_threshold=0.03,
                                    stop_probability=0.99,
                                    random_state=123)
    #x = x*z
    model_ransac.fit(x[:, np.newaxis], y)
    # Obtener los puntos que se ajustan al modelo
    inliers = model_ransac.inlier_mask_
    outliers = np.logical_not(inliers)
    return inliers, outliers, model_ransac.estimator_.coef_[0]


def mergePointClouds(clouds, name_merge='merge_cloud'):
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



#1-)
def getCloud():
    # pycc.ccPythonInstance object
    cc = pycc.GetInstance()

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
    return cc, xyz



#2-)
@numba.jit
def getCellPointCloud(xyz):
    cells = makeGrid(xyz, cell_size=1) # con cell_size= 1 funciona bastante bien, aunque tarda más
    #lista de nubes de puntos (una por celda)
    clouds = []
    for cell in cells:
        # Limites de cada celda
        x_min, y_min = cell[0]
        x_max, y_max = cell[2]
        # filtrando los puntos que estan contenidos en cada celda
        mask = np.where((xyz[:,0] >= x_min) & (xyz[:,0] <= x_max) & (xyz[:,1] >= y_min) & (xyz[:,1] <= y_max))
        cell_points = xyz[mask]
        clouds.append(cell_points)
    return cells, clouds



#para obtener percentiles con la libreria scipy indirectamente
@numba.jit
def getPercentil(data, percentil):
    data_sorted = np.sort(data)
    index = int(np.ceil((percentil / 100.0) * len(data_sorted))) - 1
    return data_sorted[index]


@numba.jit
def getTrackpoints(clouds):
    track_clouds = []
    for cell_points in clouds:
        #Trabajamos con celdas que tengan mas de 20 puntos (esto puede cambiarse)
        if cell_points.shape[0] > 20:
            #Percentil 10% de altura en cada celda
            mdt = getPercentil(cell_points[:, 2], 10)

            ##Condicion 1
            #Verificacion de que menos del 10% de puntos se situen entre mdt+0.5 y mdt+4.5
            mask_1 = np.where((cell_points[:, 2] >= mdt+0.5) & (cell_points[:, 2] <= mdt+4.5))
            condition1 = (cell_points[mask_1].shape[0] / cell_points.shape[0])*100 #Porcentaje de puntos entre [mdt+0.5 , mdt+4.5]

            if condition1 < 10.0:
                #En las celdas que cumplen la condicion, se filtran los puntos del terreno (z < mdt+0.5)
                mask_2 = np.where((cell_points[:, 2] < mdt+0.5))
                ground_points = cell_points[mask_2]

            ##Condicion 2
                #Percentiles de altura
                p10 = getPercentil(ground_points[:, 2], 10)
                p98 = getPercentil(ground_points[:, 2], 98)
                condition2 = p98-p10

                #Si la diferencia de percentiles es mayor a 10cm, los ground_points se filtran para obtener los puntos
                #que estan entre (p98-0.10 , p98)
                if condition2 > 0.10:
                    mask_3 = np.where((ground_points[:, 2] > p98-0.10) & (ground_points[:, 2] < p98))
                    track_points = ground_points[mask_3]

            ##Condicion 3
                    #Si los puntos que estan entre (p98-0.10 , p98) son menos del 50% respecto a los ground_points,
                    #estos puntos son potencialemnte puntos de riel y hacemos ajuste RANSAC para calcular la dirección
                    condition3 = (track_points.shape[0] / ground_points.shape[0])*100
                    if condition3 < 50:
                        #nos quedamos con las celdas con mas de 20 puntos
                        if track_points.shape[0] > 20:
                            track_clouds.append(track_points)
    return track_clouds



if __name__=="__main__":
    cc, xyz = getCloud()
    cells, clouds = getCellPointCloud(xyz)
    track_clouds = getTrackpoints(clouds)

    clouds =[]
    for track_points in track_clouds:
        #Ajuste RANSAC
        inliers, outliers, m = custom_ransac(track_points)
        #Si los puntos inliers del modelo RANSAC son más del 90% nos quedamos con ellos
        condition4 = (inliers.shape[0] / track_points.shape[0])*100
        if condition4 > 90.0:
            track_points = track_points[inliers]
            direction = np.full(shape=(track_points.shape[0]), fill_value=m)
            track_points = np.append(track_points, np.expand_dims(direction, axis=1), 1)

            pc= pycc.ccPointCloud(track_points[:,0], track_points[:,1], track_points[:,2])
            pc.addScalarField("RANSAC Direction", track_points[:,3])
            pc.setName("Puntos ground por celda")
            pc.setCurrentDisplayedScalarField(pc.getScalarFieldIndexByName("RANSAC Direction"))
            clouds.append(pc)

    merged_cloud = mergePointClouds(clouds, name_merge='RANSAC_inliers')
    merged_cloud.setCurrentDisplayedScalarField(merged_cloud.getScalarFieldIndexByName("RANSAC_direction"))
    cc.addToDB(merged_cloud)


    #====================================================
    #Para visualizar las celdas en CloudCompare
    #====================================================
    grid = pycc.ccPointCloud()
    for cell in cells:
        for point in cell:
            grid.addPoint(cccorelib.CCVector3(point[0], point[1], 0))
    grid.setName("Grid")
    cc.addToDB(grid)
    #====================================================
    #====================================================
    print("PROCESO FINALIZADO")



