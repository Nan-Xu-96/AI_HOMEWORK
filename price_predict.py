import numpy as np
import matplotlib.pyplot as plt 

year= np.loadtxt("/home/nx/下载/price/x.txt")
price= np.loadtxt("/home/nx/下载/price/y.txt")

year = np.concatenate(
     [np.ones((year.shape[0],1)), year.reshape(-1,1)],
     axis=1
 )

#print(year)
#print(price)

def method_one(year, price):
    # 解析解
    # 设参数为theta
    theta_pricision = np.linalg.inv(year.T.dot(year)).dot(year.T).dot(price)
    return theta_pricision

def method_two(year, price,theta):
    # 梯度下降法   
    # 初始化参数
    lamda = 0.0001
    price = price.reshape(-1,1)
    theta=theta-lamda*2/year.shape[0]*(year.T.dot(year).dot(theta)-year.T.dot(price))
    return  theta


def plot_method_one(theta):
    """只画方法一的结果。"""
    prediction = year @ theta
    x = year[:, 1]

    plt.figure(figsize=(7, 5))
    plt.scatter(x, price, color="blue", label="data")
    plt.plot(x, prediction, color="red", label="method one")
    plt.xlabel("year")
    plt.ylabel("price")
    plt.title("Method One")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


def plot_method_two(theta_history):
    """在同一张图中画出方法二不同迭代时的拟合直线。

    theta_history 中的每一项都是 (iteration, theta)。
    """
    x = year[:, 1]
    colors = plt.cm.viridis(np.linspace(0, 1, len(theta_history)))

    plt.figure(figsize=(8, 5))
    plt.scatter(x, price, color="black", label="data")

    for (iteration, theta), color in zip(theta_history, colors):
        # theta 可能是 (2, 1)，展平后便于画图。
        prediction = (year @ theta).ravel()
        plt.plot(x, prediction, color=color, label=f"iteration {iteration}")

    plt.xlabel("year")
    plt.ylabel("price")
    plt.title("Method Two: theta update")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()


# 现在只运行方法一，方便先检查方法一是否正确。
theta_one = method_one(year, price)
plot_method_one(theta_one)

# 方法二的迭代过程：只保存部分快照，最后一次性画在同一张图中。
theta_two = np.zeros((year.shape[1], 1))
theta_history = [(0, theta_two.copy())]

for i in range(1000):
    theta_two = method_two(year, price, theta_two)
    iteration = i + 1
    if iteration % 100 == 0:
        theta_history.append((iteration, theta_two.copy()))

plot_method_two(theta_history)
