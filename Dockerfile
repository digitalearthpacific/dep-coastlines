FROM ghcr.io/osgeo/gdal:ubuntu-full-3.12.4

RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    git \
    # Newer GDAL images no longer include wget; used for the tide data below
    wget \
    build-essential \
    # These 2 needed for tippecanoe
    libsqlite3-dev \
    zlib1g-dev \
    && apt-get autoclean \
    && apt-get autoremove \
    && rm -rf /var/lib/{apt,dpkg,cache,log}

# Install tippecanoe, needed for creating pmtiles file for tileserver.
# The Felt fork is used: the archived mapbox version writes MBTiles only,
# whatever the output file's extension.
RUN git clone --depth 1 --branch 2.79.0 https://github.com/felt/tippecanoe.git \
  && cd tippecanoe \
  && make -j \
  && make install

ADD . /code
WORKDIR /code

RUN python3 -m pip install --upgrade uv --break-system-packages && uv sync

# Download tide data
RUN wget -nH -r --cut-dirs=1 -P data -i data/tide_data_urls.txt

ENV PATH="/code/.venv/bin:$PATH"
