# coding=utf-8
import requests
from bs4 import BeautifulSoup
import csv
import pandas as pd
test_url="https://s.weibo.com/weibo?q=AI&xsort=hot&suball=1&timescope=custom%3A2023-01-01%3A2023-01-31&Refer=g&page=2"
user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36"
cookie="SCF=Am67Of3kICiFx3oqDZbExl3IMCORgrNuF7nqCg1taSOUp-Wb6oXCtBuiIsmnd7vQrDdnzGw2AptUlBRp8cJur8E.; SUB=_2A25F04TrDeRhGeFG4lcZ9SrPyzyIHXVmkJgjrDV8PUNbmtANLRnukW9NeHO76Qbao17mdZfQIUhrKklLcYrVIQdz; SUBP=0033WrSXqPxfM725Ws9jqgMF55529P9D9WFnrnZpyk81G347Ur.HkKI15NHD95QN1h.f1h-Xe057Ws4DqcjMi--NiK.Xi-2Ri--ciKnRi-zNSh-pS0-XeKn7Sntt; ALF=02_1761575355"
headers={"Cookie":cookie,"User-Agent":user_agent}
response=requests.get(test_url,headers=headers)

soup=BeautifulSoup(response.text)
c_list=soup.find_all("p",attrs={"node-type":"feed_list_content"})
data=[]
for post in c_list:
    nick_name=post.get("nick-name","")
    content=post.get_text(strip=True)
    data.append([nick_name,content])
df=pd.DataFrame(data,columns=["Nickname","Content"])
df.to_csv("output.csv",index=False,encoding="utf-8")

df2=pd.read_csv("output.csv",encoding="utf-8")
print(df2)
