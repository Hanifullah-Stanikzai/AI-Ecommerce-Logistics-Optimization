import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import random

file_path = "c101.txt"

with open(file_path, "r") as f:
    lines = f.readlines()

start_index = 0

for i, line in enumerate(lines):
    if "CUSTOMER" in line:
        start_index = i + 3
        break

data = []

for line in lines[start_index:]:

    parts = line.strip().split()

    if len(parts) >= 7:

        try:
            customer_id = int(parts[0])
            x = int(parts[1])
            y = int(parts[2])
            demand = int(parts[3])
            ready_time = int(parts[4])
            due_date = int(parts[5])
            service_time = int(parts[6])

            data.append([
                customer_id,
                x,
                y,
                demand,
                ready_time,
                due_date,
                service_time
            ])

        except:
            pass

df = pd.DataFrame(data, columns=[
    "customer_id",
    "x",
    "y",
    "demand",
    "ready_time",
    "due_date",
    "service_time"
])

print(df.head())

print("\nToplam müşteri sayısı:")
print(len(df))

# Distance matrix oluştur
coordinates = df[["x", "y"]].values

distance_matrix = []

for from_node in coordinates:
    
    row = []
    
    for to_node in coordinates:
        
        distance = np.sqrt(
            (from_node[0] - to_node[0])**2 +
            (from_node[1] - to_node[1])**2
        )
        
        row.append(int(distance))
    
    distance_matrix.append(row)

print("\nDistance Matrix hazır.")
print("Matrix boyutu:", len(distance_matrix))

# Bazı müşterileri iade müşterisi yap
# negatif demand = return pickup

df.loc[df.sample(15).index, "demand"] *= -1

print("\nGüncellenmiş demand değerleri:")
print(df[["customer_id", "demand"]].head(20))

from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# Veri modeli
data = {}

data["distance_matrix"] = distance_matrix
data["num_vehicles"] = 10
data["depot"] = 0

# Araç kapasitesi
data["vehicle_capacities"] = [500] * 10

# Demand listesi
data["demands"] = [abs(x) for x in df["demand"]]


# Routing manager
manager = pywrapcp.RoutingIndexManager(
    len(data["distance_matrix"]),
    data["num_vehicles"],
    data["depot"]
)

# Routing model
routing = pywrapcp.RoutingModel(manager)

# Distance callback
def distance_callback(from_index, to_index):

    from_node = manager.IndexToNode(from_index)
    to_node = manager.IndexToNode(to_index)

    return data["distance_matrix"][from_node][to_node]

transit_callback_index = routing.RegisterTransitCallback(distance_callback)

routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

# Demand callback
def demand_callback(from_index):

    from_node = manager.IndexToNode(from_index)

    return data["demands"][from_node]

demand_callback_index = routing.RegisterUnaryTransitCallback(
    demand_callback
)

# Capacity constraint
routing.AddDimensionWithVehicleCapacity(
    demand_callback_index,
    0,
    data["vehicle_capacities"],
    True,
    "Capacity"
)

# Time windows
data["time_windows"] = list(
    zip(df["ready_time"], df["due_date"])
)

# Time callback
def time_callback(from_index, to_index):

    from_node = manager.IndexToNode(from_index)
    to_node = manager.IndexToNode(to_index)

    return data["distance_matrix"][from_node][to_node]

time_callback_index = routing.RegisterTransitCallback(
    time_callback
)

# Time dimension
routing.AddDimension(
    time_callback_index,
    30,
    1500,
    False,
    "Time"
)

time_dimension = routing.GetDimensionOrDie("Time")

# Time window constraints
for location_idx, time_window in enumerate(data["time_windows"]):

    if location_idx == 0:
        continue

    index = manager.NodeToIndex(location_idx)

    time_dimension.CumulVar(index).SetRange(
        time_window[0],
        time_window[1]
    )
# Parametreler
search_parameters = pywrapcp.DefaultRoutingSearchParameters()

search_parameters.first_solution_strategy = (
    routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
)

search_parameters.local_search_metaheuristic = (
    routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
)

search_parameters.time_limit.seconds = 10
# Çözüm
solution = routing.SolveWithParameters(search_parameters)

# Sonuç
if solution:

    print("\nOPTIMIZED ROUTES:\n")

    total_distance = 0

    for vehicle_id in range(data["num_vehicles"]):

        index = routing.Start(vehicle_id)

        route_distance = 0

        route = []

        while not routing.IsEnd(index):

            node = manager.IndexToNode(index)

            route.append(node)

            previous_index = index

            index = solution.Value(routing.NextVar(index))

            route_distance += routing.GetArcCostForVehicle(
                previous_index,
                index,
                vehicle_id
            )

        route.append(0)

        print(f"Vehicle {vehicle_id + 1}: {route}")
        print(f"Distance: {route_distance}\n")

        total_distance += route_distance

    print("TOTAL DISTANCE:", total_distance)

else:

    print("Çözüm bulunamadı.")


# Koordinatlar
x = df["x"]
y = df["y"]

plt.figure(figsize=(12,8))

# Customer noktaları
plt.scatter(x, y)

# Depot'u farklı göster
plt.scatter(
    df.iloc[0]["x"],
    df.iloc[0]["y"],
    s=300,
    marker='s'
)

# Route çizimleri
for vehicle_id in range(data["num_vehicles"]):

    index = routing.Start(vehicle_id)

    route_x = []
    route_y = []

    while not routing.IsEnd(index):

        node = manager.IndexToNode(index)

        route_x.append(df.iloc[node]["x"])
        route_y.append(df.iloc[node]["y"])

        index = solution.Value(routing.NextVar(index))

    route_x.append(df.iloc[0]["x"])
    route_y.append(df.iloc[0]["y"])

    plt.plot(route_x, route_y)

plt.title("AI-Based Delivery Route Optimization")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")

plt.show()

# Random route distance hesaplama
random_nodes = list(range(1, len(df)))

random.shuffle(random_nodes)

random_route = [0] + random_nodes + [0]

random_distance = 0

for i in range(len(random_route)-1):

    from_node = random_route[i]
    to_node = random_route[i+1]

    random_distance += distance_matrix[from_node][to_node]

print("\nRANDOM ROUTE DISTANCE:", random_distance)

print("OPTIMIZED DISTANCE:", total_distance)

methods = ["Random Route", "AI Optimized"]
distances = [random_distance, total_distance]

plt.figure(figsize=(8,6))

plt.bar(methods, distances)

plt.ylabel("Total Distance")
plt.title("Before vs After Optimization")

plt.show()

# KPI ANALYSIS

distance_reduction = (
    (random_distance - total_distance)
    / random_distance
) * 100

print("\n--- KPI ANALYSIS ---")

print(f"Distance Reduction: %{distance_reduction:.2f}")

# Aktif araç sayısı
active_vehicles = 0

for vehicle_id in range(data["num_vehicles"]):

    index = routing.Start(vehicle_id)

    route_count = 0

    while not routing.IsEnd(index):

        route_count += 1

        index = solution.Value(routing.NextVar(index))

    if route_count > 1:
        active_vehicles += 1

print("Active Vehicles:", active_vehicles)

average_route_distance = total_distance / active_vehicles

print(
    f"Average Route Distance: "
    f"{average_route_distance:.2f}"
)

# TRAFFIC SIMULATION

traffic_distance_matrix = []

for i, from_node in enumerate(coordinates):

    row = []

    for j, to_node in enumerate(coordinates):

        distance = np.sqrt(
            (from_node[0] - to_node[0])**2 +
            (from_node[1] - to_node[1])**2
        )

        # Yoğun trafik bölgesi simülasyonu
        if from_node[0] > 50 and from_node[1] > 50:

            distance *= 1.3

        row.append(int(distance))

    traffic_distance_matrix.append(row)

print("\nTraffic simulation matrix oluşturuldu.")

# Traffic route distance hesaplama
# TRAFFIC DISTANCE ANALYSIS

traffic_total_distance = 0

for vehicle_id in range(data["num_vehicles"]):

    index = routing.Start(vehicle_id)

    route_distance = 0

    while not routing.IsEnd(index):

        from_node = manager.IndexToNode(index)

        previous_index = index

        index = solution.Value(routing.NextVar(index))

        to_node = manager.IndexToNode(index)

        route_distance += traffic_distance_matrix[
            from_node
        ][to_node]

    traffic_total_distance += route_distance

print(
    "\nTraffic-Affected Distance:",
    traffic_total_distance
)