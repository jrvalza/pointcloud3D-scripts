#=============================================================================================
#=================================Script en desarrollo========================================
#=============================================================================================
"""
Objetivo:
        filtrar los puntos que son de terreno (ground points) para generar curvas de nivel

Proceso:
        1-)Cargar la nube de puntos seleccionada en CloudCompare

        2-)Reducción de puntos al 50% de forma aleatoria, para hacer más agil el procesamiento de datos

        3-)Reducción de ruido con el filtro 'filter_noise' de cloudcompare

        4-)Obtención de información espectral a partir de los campos escalares RGB

        5-)Segmentación de la nube de puntos por celdas

        6-)Filtrado de puntos de terreno natural con el algoritmo Cloth Simulation Filter (filtrado geométrico)

        7-)Filtrado espectral empleando los indices ExG, vNDVI y el negativo del campo escalar rojo

Resultado:
"""

# Manejo de rutas de ejecución
import os
import sys

current_dir = os.path.dirname(os.path.abspath("__file__"))
parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

#modulos de cloudcompare
import pycc
import cccorelib

#Importación de funciones propias
from utils.utilities import getCloud, getCellPointCloud
from utils.utilities import filterCSF, espectralInfo


#Aqui inicia la ejecución del código
if __name__=="__main__":

#1-)cargamos los datos desde cloud compare
    cc, point_cloud, _ = getCloud()

#2-)reducción de puntos al 50%
    reduccion = point_cloud.size()//2
    subsample = cccorelib.CloudSamplingTools.subsampleCloudRandomly(cloud=point_cloud, newNumberOfPoints=reduccion)
    random_subsample_cloud = point_cloud.partialClone(subsample)
    #random_subsample.setName('subsample 50%')
    #cc.addToDB(random_subsample)


#3-)Eliminación de ruido
    #refcloud_2 = cccorelib.CloudSamplingTools.sorFilter(cloud=random_subsample, knn=6, nSigma=1.0)
    noisefilter = cccorelib.CloudSamplingTools.noiseFilter(cloud=random_subsample_cloud,
                                                          kernelRadius=0.1,
                                                          nSigma=1.0,
                                                          removeIsolatedPoints = True,
                                                          useKnn = False,
                                                          useAbsoluteError=False,
                                                          )
    denoised_cloud = random_subsample_cloud.partialClone(noisefilter)
    #denoised_cloud.setName('filtro de ruido')
    #cc.addToDB(denoised_cloud)


#4-)Extrayendo información extra de la nube de puntos
    xyz, field_names = espectralInfo(denoised_cloud)

#5-)segmentación de la nube de puntos por celdas
    cell_size = 40
    cells, clouds = getCellPointCloud(xyz, cell_size)


#6-)filtro (GEOMETRICO) de puntos terreno con Cloth Simulation Filter (CSF)
    #parametros del algoritmo
    smooth = True    # manejar pendientes pronunciadas después de la simulación
    threshold = 0.2  # umbral de clasificación puntos terreno y no terreno
    resolution = 0.5 # resolución de la tela
    rigidness = 2    # 1)montaña y vegetacion densa, 2)escenas complejas, 3)terrenos planos con edificios altos
    interations = 500# numero de iteraciones
    params = [smooth, threshold, resolution, rigidness, interations]
    ground, n_ground = filterCSF(clouds, field_names, params)

    #resultado a cloudcompare
    cc.addToDB(ground)
    cc.addToDB(n_ground)
    cc.updateUI()


#7-)filtro (ESPECTRAL) basado en los indices de retorno
    #ha implementar con algun indice de vegetacion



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

    del cc, point_cloud, random_subsample_cloud, noisefilter, xyz, cells, clouds, ground, n_ground

    print("PROCESO FINALIZADO")


