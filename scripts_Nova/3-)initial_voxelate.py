

import pycc
import dendromatics as dm

"""
Objetivo:
        Obtener una nube de puntos voxelizada a un tamaño de voxel en x, y, z determinado
Proceso:
        1-)Se carga la nube de puntos seleccionada en CloudCompare y se realiza una copia para que sea writeable
        2-)Se voxeliza la nube de puntos original empleando la utilidad voxelate del paquete dendromatics
        3-)Se añade la nube de puntos voxelizada a cloudcompare con los indices de cada voxel en cada punto (ScalarField voxel)
Resultado:
        Se consigue voxelizar (voxel=0.1) y renderizar la nube de puntos en la GUI de cloudCompare.
        Se obtiene nube de puntos homogenia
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

    xyz_CloudCompare = point_cloud.points() #Nube de puntos original (x y z) como numpy array de solo lectura

    #copia de la nube de puntos original
    xyz = xyz_CloudCompare.copy()
    xyz.flags.writeable = True #ndarray writeable


#2-)
#Voxelizacion
    #tamaño de voxel
    res=0.1
    voxelated_cloud, vox_to_cloud_ind, cloud_to_vox_ind = dm.voxelate(cloud=xyz, resolution_xy=res, resolution_z=res, with_n_points=False)

    x = voxelated_cloud[:,0]
    y = voxelated_cloud[:,1]
    z = voxelated_cloud[:,2]

#3-)
#Nube de puntos voxelizada
    voxels = pycc.ccPointCloud(x,y,z)
    voxels.setName("Voxels")
    #scalarfield
    voxels.addScalarField("voxel_id", cloud_to_vox_ind)
    voxels.setCurrentDisplayedScalarField(voxels.getScalarFieldIndexByName("voxel_id"))
    cc.addToDB(voxels)

#Nube de puntos original
    cloud = voxelated_cloud[vox_to_cloud_ind]
    x = cloud[:,0]
    y = cloud[:,1]
    z = cloud[:,2]
    voxels_to_point_cloud = pycc.ccPointCloud(x,y,z)
    voxels_to_point_cloud.setName("Voxels_to_point_cloud")

    #scalarfield
    voxels_to_point_cloud.addScalarField("X_coord", x)
    voxels_to_point_cloud.setCurrentDisplayedScalarField(voxels_to_point_cloud.getScalarFieldIndexByName("X_coord"))
    cc.addToDB(voxels_to_point_cloud)

    cc.updateUI()

if __name__=="__main__":
    main()
    print("PROCESO FINALIZADO")