# Archive Pooled v1

Для отправки загрузите [archive_eda.ipynb](archive_eda.ipynb) в поле «Jupyter Notebook». Ноутбук содержит сохранённые результаты. Для повторного выполнения нужны данные и код основного проекта.

Войдите в Docker Hub, создайте публичный репозиторий `archive-solution` и выполните команды из этой папки, подставив имя своего аккаунта вместо `YOUR_DOCKER_ID`.

```bash
docker build --platform linux/amd64 -t YOUR_DOCKER_ID/archive-solution:pooled-v1 .
docker push YOUR_DOCKER_ID/archive-solution:pooled-v1
```

В поле «Dockerfile» вставьте имя опубликованного образа с тегом, например `YOUR_DOCKER_ID/archive-solution:pooled-v1`. В поле «Название решения» можно указать `Archive Pooled v1`.

Macro-F1 выбранного ансамбля на локальной отложенной выборке из 980 строк составил 0,7321. Балл public пока не измерен.
